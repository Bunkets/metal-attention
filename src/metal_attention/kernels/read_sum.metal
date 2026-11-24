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

// @@header
// MLX passes very small inputs (fewer than 8 elements in MLX 0.32.4) in the
// `constant` address space instead of `device`. Metal forbids casting a pointer
// between address spaces, so we load float4s through an overloaded helper that
// works for both.
inline float4 load_float4(const device float* p, uint i) {
    return reinterpret_cast<const device float4*>(p)[i];  // one 16-byte load
}
inline float4 load_float4(const constant float* p, uint i) {
    return float4(p[4 * i], p[4 * i + 1], p[4 * i + 2], p[4 * i + 3]);
}

// @@body
uint g = thread_position_in_grid.x;
uint T = threads_per_grid.x;
float4 acc = float4(0.0f);
for (uint i = g; i < uint(n_vec); i += T) {
    acc += load_float4(inp, i);
}
float s = simd_sum(acc.x + acc.y + acc.z + acc.w);
if (thread_index_in_simdgroup == 0) {
    out[g / 32] = s;
}
