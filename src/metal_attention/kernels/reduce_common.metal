// reduce_common.metal — helpers shared by every reduction kernel.
//
// A reduction folds many values into one with an associative operator:
// sum (identity 0) or max (identity -inf). We select the operator with a
// compile-time template parameter OP (0 = sum, 1 = max) so one source file
// serves both, and the compiler deletes the untaken branch.
//
// All accumulation happens in float32 even when the input is half/bfloat:
// summing a million halves in half precision would lose almost all accuracy.

// @@header
constant constexpr int OP_SUM = 0;
constant constexpr int OP_MAX = 1;

template <int OP>
inline float reduce_identity() {
    return OP == OP_SUM ? 0.0f : -INFINITY;
}

template <int OP>
inline float reduce_combine(float a, float b) {
    return OP == OP_SUM ? a + b : metal::max(a, b);
}

// Reduce across the 32 lanes of a SIMD-group in hardware (no memory traffic):
// every lane receives the result.
template <int OP>
inline float simd_reduce(float v) {
    return OP == OP_SUM ? simd_sum(v) : simd_max(v);
}

// Reduce one value per thread across a whole threadgroup; returns the result
// in EVERY thread. `buf` must hold >= 32 floats of threadgroup memory.
//   Step 1: each SIMD-group reduces its 32 values with simd_reduce.
//   Step 2: lane 0 of each SIMD-group parks its result in buf[simd_id].
//   Step 3: every SIMD-group reads the (<= 32) parked values and reduces
//           them again, so all threads end up with the same answer.
// The leading barrier makes it safe to call twice in a row with the same
// buffer (the second call must not overwrite values the first is reading).
template <int OP>
inline float threadgroup_reduce(float v, threadgroup float* buf,
                                uint lid, uint lane, uint simd_id, uint n_simd) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v = simd_reduce<OP>(v);
    if (lane == 0) {
        buf[simd_id] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v = (lane < n_simd) ? buf[lane] : reduce_identity<OP>();
    return simd_reduce<OP>(v);
}

// Load 4 consecutive elements of type T as a float4, from either address
// space (MLX binds inputs with < 8 elements as `constant`, see Ch. 0).
template <typename T>
inline float4 load4(const device T* p, uint i) {
    return float4(reinterpret_cast<const device vec<T, 4>*>(p)[i]);
}
template <typename T>
inline float4 load4(const constant T* p, uint i) {
    return float4(float(p[4 * i]), float(p[4 * i + 1]), float(p[4 * i + 2]), float(p[4 * i + 3]));
}
