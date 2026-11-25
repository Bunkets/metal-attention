// decode_split_gqa_tg.metal — decode attention, version 5: head chunks
// share K/V INSIDE one threadgroup.
//
// Version 4 caps the heads per thread at HPT (register budget) and covers the
// NCH = ceil(GROUP / HPT) head chunks of a KV head with NCH separate
// threadgroups. Measured: those threadgroups do NOT reliably share the K/V
// rows through the cache, so DRAM traffic grows NCH-fold (Ch. 3).
//
// Here the NCH chunks live in ONE threadgroup. SIMD-groups are paired up
// (tripled, ...): SIMD-group sg serves head chunk  hc = sg % NCH  and walks
// keys  l = l_begin + sg / NCH,  + n_sg / NCH, ...  So the NCH SIMD-groups of
// a "team" read the same K/V row at about the same time on the same GPU core:
// one DRAM read, the rest hit the core's cache.
//
// VEC (version 6): when true, each lane loads its E-element slice of a K or
// V row with ONE vector load (vec<T, E>, e.g. half4 = 8 bytes) instead of E
// scalar loads. The slice is contiguous and 2E-byte aligned (D and the row
// starts are multiples of E), so the cast is legal.
//
// Template: T, D, GROUP, HPT, VEC.  Requires n_sg % NCH == 0 and n_sg <= MAX_SG.
// Grid: (B * Hkv) x n_splits threadgroups.
// Inputs:  q (B, Hq, D), k, v (B, Hkv, cap, D), Hq, L, cap, chunk, scale  (rows >= L are ignored)
// Outputs: as decode_split_gqa.metal.

// @@header
// @@include decode_common
constant constexpr uint MAX_SG = 8;

// @@body
constexpr int E = D / 32;
constexpr uint NCH = (GROUP + HPT - 1) / HPT;
uint n_splits = threadgroups_per_grid.y;
uint bkv = threadgroup_position_in_grid.x;
uint split = threadgroup_position_in_grid.y;
uint Hkv = uint(Hq) / uint(GROUP);
uint b = bkv / Hkv, kvh = bkv % Hkv;
uint lane = thread_index_in_simdgroup;
uint sg = simdgroup_index_in_threadgroup;
uint n_sg = simdgroups_per_threadgroup;
uint hc = sg % NCH;            // my head chunk
uint team = sg / NCH;          // which key stream I follow
uint n_team = n_sg / NCH;

uint l_begin = split * uint(chunk);
uint l_end = metal::min(uint(L), l_begin + uint(chunk));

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

uint kv_base = bkv * uint(cap) * D + lane * E;
for (uint l = l_begin + team; l < l_end; l += n_team) {
    uint off = kv_base + l * D;
    float kk[E], vv[E];
    if (VEC) {
        vec<T, E> kx = *reinterpret_cast<const device vec<T, E>*>(k + off);
        vec<T, E> vx = *reinterpret_cast<const device vec<T, E>*>(v + off);
        for (int e = 0; e < E; ++e) { kk[e] = float(kx[e]); vv[e] = float(vx[e]); }
    } else {
        for (int e = 0; e < E; ++e) { kk[e] = float(k[off + e]); vv[e] = float(v[off + e]); }
    }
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

// Merge: for the g-th head of every chunk, SIMD-group hc (< NCH) combines the
// n_team states of the SIMD-groups that served chunk hc.
threadgroup float tg_m[MAX_SG], tg_z[MAX_SG], tg_acc[MAX_SG * D];
for (int g = 0; g < int(HPT); ++g) {
    if (lane == 0) { tg_m[sg] = m[g]; tg_z[sg] = z[g]; }
    for (int e = 0; e < E; ++e) tg_acc[sg * D + lane * E + e] = acc[g][e];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < NCH && g < n_h) {   // here sg plays the role of the chunk index
        float M = -INFINITY;
        for (uint t = 0; t < n_team; ++t) M = metal::max(M, tg_m[t * NCH + sg]);
        float Z = 0.0f, o[E];
        for (int e = 0; e < E; ++e) o[e] = 0.0f;
        for (uint t = 0; t < n_team; ++t) {
            uint j = t * NCH + sg;
            float w = rescale(tg_m[j], M);
            Z += tg_z[j] * w;
            for (int e = 0; e < E; ++e) o[e] += tg_acc[j * D + lane * E + e] * w;
        }
        uint p_idx = (b * uint(Hq) + h0 + g) * n_splits + split;
        if (lane == 0) { part_m[p_idx] = M; part_z[p_idx] = Z; }
        for (int e = 0; e < E; ++e) part_acc[p_idx * D + lane * E + e] = o[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
