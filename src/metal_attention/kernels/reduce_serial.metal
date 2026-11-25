// reduce_serial.metal — reduction, version 1: "one thread does the work".
//
// Each thread loads ONE element into threadgroup memory; then thread 0 of the
// threadgroup walks all of them in a serial loop and writes one partial
// result per threadgroup. Correct, but 255 of 256 threads sit idle while
// thread 0 does 256 dependent steps. The Python wrapper re-launches the kernel
// on the partials until a single value remains.
//
// Template: T (input type), OP (0 sum, 1 max). Inputs: inp (T), n (int).
// Output: out (float32), one value per threadgroup.

// @@header
// @@include reduce_common

// @@body
uint gid = thread_position_in_grid.x;
uint lid = thread_position_in_threadgroup.x;
uint tg_size = threads_per_threadgroup.x;
threadgroup float buf[1024];  // max threadgroup size on Apple GPUs

buf[lid] = gid < uint(n) ? float(inp[gid]) : reduce_identity<OP>();
// Wait until every thread's store is visible to thread 0.
threadgroup_barrier(mem_flags::mem_threadgroup);

if (lid == 0) {
    float acc = reduce_identity<OP>();
    for (uint i = 0; i < tg_size; ++i) {
        acc = reduce_combine<OP>(acc, buf[i]);
    }
    out[threadgroup_position_in_grid.x] = acc;
}
