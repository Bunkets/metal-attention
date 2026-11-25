// softmax_naive.metal — the textbook formula WITHOUT the max subtraction.
//
//   softmax(x)_j = exp(x_j) / sum_k exp(x_k)
//
// Kept only as a cautionary example: exp(89) already overflows float32
// (max ~3.4e38 ≈ exp(88.7)), and exp(12) overflows half (max 65504), so any
// row containing a moderately large logit produces inf / inf = NaN.
// Same structure as softmax.metal minus pass 1.
//
// Template: T. Inputs: x (T, rows x cols), cols (int). Output: out (T).

// @@header
// @@include reduce_common

// @@body
uint row = threadgroup_position_in_grid.x;
uint lid = thread_position_in_threadgroup.x;
uint T_ = threads_per_threadgroup.x;
uint base = row * uint(cols);
threadgroup float buf[32];

float s = 0.0f;
for (uint j = lid; j < uint(cols); j += T_) {
    s += metal::exp(float(x[base + j]));
}
s = threadgroup_reduce<OP_SUM>(s, buf, lid, thread_index_in_simdgroup,
                               simdgroup_index_in_threadgroup, simdgroups_per_threadgroup);
for (uint j = lid; j < uint(cols); j += T_) {
    out[base + j] = static_cast<T>(metal::exp(float(x[base + j])) / s);
}
