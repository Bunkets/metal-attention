// decode_online.metal — decode attention, version 1: single pass, online softmax.
//
// Still one threadgroup per (batch, query head), like decode_naive.metal, but:
//   * keys are distributed over SIMD-groups: SIMD-group g handles keys
//     g, g + G, g + 2G, ... (G = SIMD-groups per threadgroup);
//   * within a SIMD-group the 32 lanes split the HEAD DIMENSION: lane i holds
//     q[iE .. iE+E) and reads K[l][iE .. iE+E). One key row is one coalesced
//     read, and the dot product is a simd_sum of the 32 partial sums;
//   * scores are never stored: each SIMD-group keeps an online-softmax state
//     (m, z, acc) and reads V[l] right after K[l] — ONE pass over the cache;
//   * at the end the G per-SIMD-group states are merged in threadgroup memory.
//
// Template: T, D (head dim, multiple of 32), GROUP (Hq / Hkv).
// Inputs:  q (B, Hq, D), k, v (B, Hkv, cap, D), Hq (int), L (int), cap (int), scale (float)
//          Only the first L of the cap rows per head are attended to (cap >= L):
//          a preallocated cache can be passed WITHOUT slicing (= without a copy).
// Output:  out (B, Hq, D)

// @@header
// @@include decode_common

// @@body
constexpr int E = D / 32;                 // elements per lane
uint bh = threadgroup_position_in_grid.x; // b * Hq + h
uint b = bh / uint(Hq), h = bh % uint(Hq);
uint kvh = h / uint(GROUP);
uint Hkv = uint(Hq) / uint(GROUP);
uint lane = thread_index_in_simdgroup;
uint sg = simdgroup_index_in_threadgroup;
uint n_sg = simdgroups_per_threadgroup;

// This lane's slice of q, pre-multiplied by the softmax scale.
float qv[E];
for (int e = 0; e < E; ++e) {
    qv[e] = float(q[bh * D + lane * E + e]) * scale;
}

uint kv_base = (b * Hkv + kvh) * uint(cap) * D + lane * E;
float m = -INFINITY, z = 0.0f, acc[E];
for (int e = 0; e < E; ++e) acc[e] = 0.0f;

for (uint l = sg; l < uint(L); l += n_sg) {
    uint off = kv_base + l * D;
    float part = 0.0f;
    for (int e = 0; e < E; ++e) part += qv[e] * float(k[off + e]);
    float s = simd_sum(part);              // full dot product, in every lane
    float m_new = metal::max(m, s);
    float c = rescale(m, m_new);
    float p = metal::exp(s - m_new);
    z = z * c + p;
    for (int e = 0; e < E; ++e) acc[e] = acc[e] * c + p * float(v[off + e]);
    m = m_new;
}

// Merge the n_sg states. Each SIMD-group parks (m, z, acc[D]) in threadgroup memory.
threadgroup float tg_m[32], tg_z[32], tg_acc[32 * D];
if (lane == 0) { tg_m[sg] = m; tg_z[sg] = z; }
for (int e = 0; e < E; ++e) tg_acc[sg * D + lane * E + e] = acc[e];
threadgroup_barrier(mem_flags::mem_threadgroup);

if (sg == 0) {
    float M = -INFINITY;
    for (uint g = 0; g < n_sg; ++g) M = metal::max(M, tg_m[g]);
    float Z = 0.0f, o[E];
    for (int e = 0; e < E; ++e) o[e] = 0.0f;
    for (uint g = 0; g < n_sg; ++g) {
        float w = rescale(tg_m[g], M);     // 0 for a SIMD-group that saw no key
        Z += tg_z[g] * w;
        for (int e = 0; e < E; ++e) o[e] += tg_acc[g * D + lane * E + e] * w;
    }
    for (int e = 0; e < E; ++e) out[bh * D + lane * E + e] = static_cast<T>(o[e] / Z);
}
