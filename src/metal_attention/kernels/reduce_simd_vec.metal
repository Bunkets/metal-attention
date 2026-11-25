// reduce_simd_vec.metal — reduction, version 4: more work per thread.
//
// Versions 1–3 give every thread a single element, so most of the time goes
// into launching threads and combining partial results, not into reading
// memory. Here each thread first folds MANY elements into a private register
// (grid-stride loop, 4 elements per 16-byte vector load), and only then
// joins the SIMD-group/threadgroup reduction. The grid is capped by the
// wrapper, so the number of partials (one per threadgroup) stays small.
//
// Template: T, OP. Inputs: inp (T, length n), n (int).
// Output: out (float32, one value per threadgroup).

// @@header
// @@include reduce_common

// @@body
uint gid = thread_position_in_grid.x;
uint n_threads = threads_per_grid.x;
uint n_vec = uint(n) / 4;
threadgroup float buf[32];

float acc = reduce_identity<OP>();
for (uint i = gid; i < n_vec; i += n_threads) {
    float4 x = load4(inp, i);
    acc = reduce_combine<OP>(acc, reduce_combine<OP>(reduce_combine<OP>(x.x, x.y),
                                                     reduce_combine<OP>(x.z, x.w)));
}
// The last n % 4 elements (if any) don't fill a vector: threads 0..2 take one each.
uint tail = 4 * n_vec + gid;
if (tail < uint(n)) {
    acc = reduce_combine<OP>(acc, float(inp[tail]));
}

acc = threadgroup_reduce<OP>(acc, buf, thread_position_in_threadgroup.x,
                             thread_index_in_simdgroup, simdgroup_index_in_threadgroup,
                             simdgroups_per_threadgroup);
if (thread_position_in_threadgroup.x == 0) {
    out[threadgroup_position_in_grid.x] = acc;
}
