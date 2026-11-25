// softmax.metal — numerically stable row-wise softmax, one threadgroup per row.
//
//   softmax(x)_j = exp(x_j - m) / sum_k exp(x_k - m),   m = max_k x_k
//
// Subtracting the row maximum m does not change the result (it cancels in
// the ratio) but guarantees every exponent is <= 0, so exp() never overflows.
// Three passes over the row, all by the same threadgroup:
//   1. each thread scans a strided slice for its local max; threadgroup max.
//   2. each thread sums exp(x - m) over its slice;          threadgroup sum.
//   3. each thread writes exp(x - m) / sum for its slice.
// Thread `lid` handles columns lid, lid + T, lid + 2T, ... (T = threadgroup
// size), so at every step adjacent threads touch adjacent columns: coalesced.
//
// Template: T. Inputs: x (T, shape rows x cols), cols (int). Output: out (T).

// @@header
// @@include reduce_common

// @@body
uint row = threadgroup_position_in_grid.x;
uint lid = thread_position_in_threadgroup.x;
uint T_ = threads_per_threadgroup.x;
uint base = row * uint(cols);
threadgroup float buf[32];

// Pass 1: row maximum.
float m = -INFINITY;
for (uint j = lid; j < uint(cols); j += T_) {
    m = metal::max(m, float(x[base + j]));
}
m = threadgroup_reduce<OP_MAX>(m, buf, lid, thread_index_in_simdgroup,
                               simdgroup_index_in_threadgroup, simdgroups_per_threadgroup);

// Pass 2: sum of shifted exponentials.
float s = 0.0f;
for (uint j = lid; j < uint(cols); j += T_) {
    s += metal::exp(float(x[base + j]) - m);
}
s = threadgroup_reduce<OP_SUM>(s, buf, lid, thread_index_in_simdgroup,
                               simdgroup_index_in_threadgroup, simdgroups_per_threadgroup);

// Pass 3: normalize and write.
float inv = 1.0f / s;
for (uint j = lid; j < uint(cols); j += T_) {
    out[base + j] = static_cast<T>(metal::exp(float(x[base + j]) - m) * inv);
}
