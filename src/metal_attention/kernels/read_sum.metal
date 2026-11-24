// read_sum.metal — a read-only bandwidth probe.
//
// A copy kernel moves 2 bytes of traffic (1 read + 1 write) per byte of
// data. Decode attention is dominated by *reads* of the KV cache, so we also
// want to know how fast the GPU can read when it barely writes anything.
//
// Every thread walks the array with a *grid-stride loop*: thread g reads
// float4 number g, then g + T, g + 2T, ... where T = total threads. At every
// step the 32 threads of a SIMD-group read 32 consecutive float4s, so the
// accesses stay coalesced. Each thread keeps a private running sum (so the
// compiler cannot delete the loads), then the 32 lanes of a SIMD-group
// combine their sums with simd_sum and lane 0 writes ONE float. Writes are
// therefore ~1/(32 * loads-per-thread) of reads: negligible.
//
// Inputs:  inp   (float32, length 4*n_vec)
//          n_vec (int)
// Outputs: out   (float32, one partial sum per SIMD-group in the grid)

// @@body
uint g = thread_position_in_grid.x;
uint T = threads_per_grid.x;
const device float4* src = reinterpret_cast<const device float4*>(inp);

float4 acc = float4(0.0f);
for (uint i = g; i < uint(n_vec); i += T) {
    acc += src[i];
}
float s = simd_sum(acc.x + acc.y + acc.z + acc.w);
if (thread_index_in_simdgroup == 0) {
    out[g / 32] = s;
}
