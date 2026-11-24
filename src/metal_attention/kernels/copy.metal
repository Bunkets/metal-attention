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

// @@body
uint i = thread_position_in_grid.x;
if (i < uint(n_vec)) {
    // Reinterpret the float* buffers as float4* so each load/store is one
    // 16-byte transaction instead of four 4-byte ones.
    const device float4* src = reinterpret_cast<const device float4*>(inp);
    device float4* dst = reinterpret_cast<device float4*>(out);
    dst[i] = src[i];
}
