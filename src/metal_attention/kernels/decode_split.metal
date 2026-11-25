// decode_split.metal — decode attention, version 2: split-K ("flash decoding").
//
// Version 1 launches only B * Hq threadgroups (12 for Qwen2.5-1.5B at B = 1),
// so at long L most of the GPU idles. Here the KEY SEQUENCE is split into
// n_splits contiguous chunks and each (b, h, split) gets its own threadgroup:
// B * Hq * n_splits threadgroups in total. Each threadgroup runs version 1's
// single-pass loop over ITS chunk only and writes an UNNORMALIZED partial
// state (m, z, acc[D]) to scratch memory; decode_merge.metal then combines
// the n_splits partials per head with the merge rule (decode_common.metal).
//
// Template: T, D, GROUP.
// Inputs:  q (B, Hq, D), k, v (B, Hkv, L, D), Hq, L, chunk (keys per split), scale
// Outputs: part_m, part_z (B*Hq, n_splits) float32;  part_acc (B*Hq, n_splits, D) float32

// @@header
// @@include decode_common

// @@body
constexpr int E = D / 32;
uint n_splits = threadgroups_per_grid.y;
uint bh = threadgroup_position_in_grid.x;
uint split = threadgroup_position_in_grid.y;
uint b = bh / uint(Hq), h = bh % uint(Hq);
uint kvh = h / uint(GROUP);
uint Hkv = uint(Hq) / uint(GROUP);
uint lane = thread_index_in_simdgroup;
uint sg = simdgroup_index_in_threadgroup;
uint n_sg = simdgroups_per_threadgroup;

uint l_begin = split * uint(chunk);
uint l_end = metal::min(uint(L), l_begin + uint(chunk));

float qv[E];
for (int e = 0; e < E; ++e) qv[e] = float(q[bh * D + lane * E + e]) * scale;

uint kv_base = (b * Hkv + kvh) * uint(L) * D + lane * E;
float m = -INFINITY, z = 0.0f, acc[E];
for (int e = 0; e < E; ++e) acc[e] = 0.0f;

for (uint l = l_begin + sg; l < l_end; l += n_sg) {
    uint off = kv_base + l * D;
    float part = 0.0f;
    for (int e = 0; e < E; ++e) part += qv[e] * float(k[off + e]);
    float s = simd_sum(part);
    float m_new = metal::max(m, s);
    float c = rescale(m, m_new);
    float p = metal::exp(s - m_new);
    z = z * c + p;
    for (int e = 0; e < E; ++e) acc[e] = acc[e] * c + p * float(v[off + e]);
    m = m_new;
}

// Merge the SIMD-groups of this threadgroup (as in version 1), but write the
// result UNNORMALIZED, with its own max, for the cross-split merge.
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
        float w = rescale(tg_m[g], M);
        Z += tg_z[g] * w;
        for (int e = 0; e < E; ++e) o[e] += tg_acc[g * D + lane * E + e] * w;
    }
    uint p_idx = bh * n_splits + split;
    if (lane == 0) { part_m[p_idx] = M; part_z[p_idx] = Z; }
    for (int e = 0; e < E; ++e) part_acc[p_idx * D + lane * E + e] = o[e];
}
