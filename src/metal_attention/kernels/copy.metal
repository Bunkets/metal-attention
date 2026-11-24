// copy.metal — the simplest possible memory-bound kernel.
//
// Each thread moves exactly one float4 (16 bytes) from `inp` to `out`.
// Adjacent threads touch adjacent 16-byte chunks, so a SIMD-group of 32
// threads reads one contiguous 512-byte span: perfectly coalesced.
// There is no arithmetic at all, so the runtime is set purely by how fast
// DRAM can stream bytes in and out. That makes it a bandwidth probe.
//
// Inputs:  inp   (float32, length 4*n_vec)
//          n_vec (int, number of float4 elements)
// Outputs: out   (float32, same shape as inp)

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
uint i = thread_position_in_grid.x;
if (i < uint(n_vec)) {
    // Treat the float buffers as float4 buffers so each load/store is one
    // 16-byte transaction instead of four 4-byte ones.
    device float4* dst = reinterpret_cast<device float4*>(out);
    dst[i] = load_float4(inp, i);
}
