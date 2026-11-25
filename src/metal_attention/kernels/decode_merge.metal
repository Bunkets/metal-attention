// decode_merge.metal — second kernel of split-K decode: combine the partial
// states of all splits of one (b, head) into the final output.
//
// One SIMD-group per (b, head); lane i owns output elements [iE, iE + E).
//   M   = max_j m_j
//   Z   = sum_j z_j e^{m_j - M}
//   out = (sum_j acc_j e^{m_j - M}) / Z
// Splits that received no keys carry m = -inf and contribute weight 0.
//
// Template: T (output dtype), D.
// Inputs:  part_m, part_z (BH, S), part_acc (BH, S, D) float32, n_splits (int)
// Output:  out (BH, D) of T

// @@header
// @@include decode_common

// @@body
constexpr int E = D / 32;
uint bh = threadgroup_position_in_grid.x;
uint lane = thread_index_in_simdgroup;
uint S = uint(n_splits);

float M = -INFINITY;
for (uint j = 0; j < S; ++j) M = metal::max(M, part_m[bh * S + j]);
float Z = 0.0f, o[E];
for (int e = 0; e < E; ++e) o[e] = 0.0f;
for (uint j = 0; j < S; ++j) {
    float w = rescale(part_m[bh * S + j], M);
    Z += part_z[bh * S + j] * w;
    for (int e = 0; e < E; ++e) o[e] += part_acc[(bh * S + j) * D + lane * E + e] * w;
}
for (int e = 0; e < E; ++e) out[bh * D + lane * E + e] = static_cast<T>(o[e] / Z);
