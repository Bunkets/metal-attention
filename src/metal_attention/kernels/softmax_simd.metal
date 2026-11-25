// softmax_simd.metal — row softmax for SHORT rows: one SIMD-group per row,
// the whole row held in registers.
//
// softmax.metal gives every row a whole threadgroup and walks the row three
// times with barriers in between. For a 128-element row that is a lot of
// coordination for very little data: the kernel ends up limited by latency
// (barriers, dependent reductions), not by DRAM bandwidth.
//
// Here a row is owned by ONE SIMD-group (32 lanes). Lane `l` loads elements
// l, l + 32, l + 64, ... into a private register array `vals[N]` — the row is
// read from memory exactly once. Max and sum are computed with simd_max /
// simd_sum, which need no threadgroup memory and no barriers. A threadgroup
// holds several SIMD-groups, i.e. several independent rows.
//
// Template: T (dtype), N (elements per lane, compile-time so `vals` lives in
// registers; the wrapper picks the smallest power of two with 32 * N >= cols).
// Inputs: x (T, rows x cols), rows (int), cols (int). Output: out (T).

// @@body
uint lane = thread_index_in_simdgroup;
uint row = threadgroup_position_in_grid.x * simdgroups_per_threadgroup + simdgroup_index_in_threadgroup;
if (row >= uint(rows)) {
    return;  // whole SIMD-group exits together: no divergence inside simd_* calls
}
uint base = row * uint(cols);

float vals[N];
float m = -INFINITY;
for (int i = 0; i < N; ++i) {
    uint j = lane + 32 * i;
    vals[i] = j < uint(cols) ? float(x[base + j]) : -INFINITY;
    m = metal::max(m, vals[i]);
}
m = simd_max(m);

float s = 0.0f;
for (int i = 0; i < N; ++i) {
    vals[i] = metal::exp(vals[i] - m);  // exp(-inf) = 0 for padding lanes
    s += vals[i];
}
s = simd_sum(s);

float inv = 1.0f / s;
for (int i = 0; i < N; ++i) {
    uint j = lane + 32 * i;
    if (j < uint(cols)) {
        out[base + j] = static_cast<T>(vals[i] * inv);
    }
}
