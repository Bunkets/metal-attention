// reduce_simd.metal — reduction, version 3: SIMD-group intrinsics.
//
// The 32 threads of a SIMD-group execute in lockstep and can exchange
// register values directly, so simd_sum / simd_max reduce 32 values with no
// threadgroup memory and no barrier. Only the per-SIMD-group results (8 for a
// 256-thread threadgroup) go through threadgroup memory. See
// threadgroup_reduce() in reduce_common.metal.
//
// Template: T, OP. Inputs: inp (T), n (int). Output: out (float32 per threadgroup).

// @@header
// @@include reduce_common

// @@body
uint gid = thread_position_in_grid.x;
threadgroup float buf[32];

float v = gid < uint(n) ? float(inp[gid]) : reduce_identity<OP>();
v = threadgroup_reduce<OP>(v, buf, thread_position_in_threadgroup.x,
                           thread_index_in_simdgroup, simdgroup_index_in_threadgroup,
                           simdgroups_per_threadgroup);
if (thread_position_in_threadgroup.x == 0) {
    out[threadgroup_position_in_grid.x] = v;
}
