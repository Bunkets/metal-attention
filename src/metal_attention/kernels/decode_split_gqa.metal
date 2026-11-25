// decode_split_gqa.metal — decode attention, version 3: split-K + GQA sharing.
//
// With grouped-query attention, GROUP query heads read the SAME K/V rows.
// Versions 1-2 give each query head its own threadgroup, so every K/V byte is
// requested GROUP times (the cache may absorb some of that, but not reliably).
// Here one threadgroup handles all GROUP query heads of one KV head:
// it loads each K row and V row ONCE into registers and updates GROUP
// independent online-softmax states. DRAM traffic drops to the compulsory
// 2 * Hkv * L * D * itemsize bytes.
//
// REGISTER BUDGET. Each thread keeps q, the running max/sum and an E-wide
// accumulator for every head it serves. Measured (Ch. 3, bug #10): with
// D = 128 the kernel runs at ~78 GB/s for up to 5 heads per thread and
// ~2.7x slower from 6 heads on (a register-pressure cliff). So a threadgroup
// serves only HPT ("heads per threadgroup") of the GROUP heads; the GROUP heads
// of one KV head are covered by NCH = ceil(GROUP / HPT) threadgroups that run
// back to back and re-read the same K/V rows, mostly from cache.
// Version 3 is HPT = GROUP; version 4 caps HPT at 4.
//
// Grid: (B * Hkv * NCH) x n_splits threadgroups. At most MAX_SG SIMD-groups
// per threadgroup (the wrapper enforces it) so the merge buffer fits.
//
// Template: T, D, GROUP, HPT.
// Inputs:  q (B, Hq, D), k, v (B, Hkv, L, D), Hq, L, chunk, scale
// Outputs: part_m, part_z (B*Hq, S), part_acc (B*Hq, S, D) float32  — as version 2

// @@header
// @@include decode_common
constant constexpr uint MAX_SG = 8;

// @@body
constexpr int E = D / 32;
uint n_splits = threadgroups_per_grid.y;
constexpr uint NCH = (GROUP + HPT - 1) / HPT;  // head chunks per KV head
uint bkv = threadgroup_position_in_grid.x / NCH;   // b * Hkv + kvh
uint hc = threadgroup_position_in_grid.x % NCH;    // which chunk of heads
uint split = threadgroup_position_in_grid.y;
uint Hkv = uint(Hq) / uint(GROUP);
uint b = bkv / Hkv, kvh = bkv % Hkv;
uint lane = thread_index_in_simdgroup;
uint sg = simdgroup_index_in_threadgroup;
uint n_sg = simdgroups_per_threadgroup;

uint l_begin = split * uint(chunk);
uint l_end = metal::min(uint(L), l_begin + uint(chunk));

// This threadgroup serves query heads h0 .. h0 + n_h - 1 (all share KV head kvh).
uint h0 = kvh * uint(GROUP) + hc * HPT;
int n_h = metal::min(int(HPT), int(GROUP) - int(hc * HPT));
float qv[HPT][E];
for (int g = 0; g < HPT; ++g)
    for (int e = 0; e < E; ++e)
        qv[g][e] = g < n_h ? float(q[(b * uint(Hq) + h0 + g) * D + lane * E + e]) * scale : 0.0f;

float m[HPT], z[HPT], acc[HPT][E];
for (int g = 0; g < HPT; ++g) {
    m[g] = -INFINITY; z[g] = 0.0f;
    for (int e = 0; e < E; ++e) acc[g][e] = 0.0f;
}

uint kv_base = bkv * uint(L) * D + lane * E;
for (uint l = l_begin + sg; l < l_end; l += n_sg) {
    uint off = kv_base + l * D;
    float kk[E], vv[E];
    for (int e = 0; e < E; ++e) { kk[e] = float(k[off + e]); vv[e] = float(v[off + e]); }
    // Always process all HPT heads, with a loop bound known at COMPILE time.
    // In an uneven last chunk the missing heads have q = 0 and are simply never
    // written out. A loop bounded by the runtime n_h (or one that breaks at
    // n_h) is not fully unrolled; the per-head arrays are then indexed
    // dynamically, leave registers, and the kernel slows ~2-3x (Ch. 3, bug #14).
    for (int g = 0; g < int(HPT); ++g) {
        float part = 0.0f;
        for (int e = 0; e < E; ++e) part += qv[g][e] * kk[e];
        float s = simd_sum(part);
        float m_new = metal::max(m[g], s);
        float c = rescale(m[g], m_new);
        float p = metal::exp(s - m_new);
        z[g] = z[g] * c + p;
        for (int e = 0; e < E; ++e) acc[g][e] = acc[g][e] * c + p * vv[e];
        m[g] = m_new;
    }
}

// Merge SIMD-groups one query head at a time, so the buffer holds only
// n_sg * D floats (<= 8 * 128 * 4 B = 4 KiB) instead of n_sg * HPT * D.
threadgroup float tg_m[MAX_SG], tg_z[MAX_SG], tg_acc[MAX_SG * D];
for (int g = 0; g < int(HPT); ++g) {
    if (lane == 0) { tg_m[sg] = m[g]; tg_z[sg] = z[g]; }
    for (int e = 0; e < E; ++e) tg_acc[sg * D + lane * E + e] = acc[g][e];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && g < n_h) {
        float M = -INFINITY;
        for (uint j = 0; j < n_sg; ++j) M = metal::max(M, tg_m[j]);
        float Z = 0.0f, o[E];
        for (int e = 0; e < E; ++e) o[e] = 0.0f;
        for (uint j = 0; j < n_sg; ++j) {
            float w = rescale(tg_m[j], M);
            Z += tg_z[j] * w;
            for (int e = 0; e < E; ++e) o[e] += tg_acc[j * D + lane * E + e] * w;
        }
        uint p_idx = (b * uint(Hq) + h0 + g) * n_splits + split;
        if (lane == 0) { part_m[p_idx] = M; part_z[p_idx] = Z; }
        for (int e = 0; e < E; ++e) part_acc[p_idx * D + lane * E + e] = o[e];
    }
    // Don't let the next head overwrite the buffer while SIMD-group 0 reads it.
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
