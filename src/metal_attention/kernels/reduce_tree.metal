// reduce_tree.metal — reduction, version 2: a tree in threadgroup memory.
//
// Same loading as version 1, but the combine is a binary tree: in round 1
// threads 0..127 each add buf[i + 128] into buf[i]; in round 2 threads 0..63
// add buf[i + 64]; ... after log2(256) = 8 rounds buf[0] holds the result.
// Every round needs a barrier, because round r+1 reads what round r wrote.
//
// Template: T, OP. Inputs: inp (T), n (int). Output: out (float32 per threadgroup).
// Requires: threadgroup size is a power of two.

// @@header
// @@include reduce_common

// @@body
uint gid = thread_position_in_grid.x;
uint lid = thread_position_in_threadgroup.x;
uint tg_size = threads_per_threadgroup.x;
threadgroup float buf[1024];

buf[lid] = gid < uint(n) ? float(inp[gid]) : reduce_identity<OP>();
threadgroup_barrier(mem_flags::mem_threadgroup);

for (uint stride = tg_size / 2; stride > 0; stride /= 2) {
    if (lid < stride) {
        buf[lid] = reduce_combine<OP>(buf[lid], buf[lid + stride]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
if (lid == 0) {
    out[threadgroup_position_in_grid.x] = buf[0];
}
