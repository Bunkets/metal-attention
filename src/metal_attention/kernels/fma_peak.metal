// fma_peak.metal — a compute-bound probe (peak arithmetic throughput).
//
// The opposite of copy.metal: almost no memory traffic, lots of math.
// Each thread runs 8 *independent* fused-multiply-add (FMA) chains of type T4
// (a 4-wide vector, e.g. float4 or half4) for `iters` iterations.
// Independent chains matter: a single chain a = fma(a, b, c) must wait for
// the previous FMA to finish (a data dependency), which exposes the ALU's
// latency. With 8 chains in flight the scheduler can always issue new work.
//
// FLOPs per thread = iters * 8 chains * 4 lanes * 2 (an FMA is mul + add).
//
// Inputs:  seed  (T, length >= threads) — loaded so values are not
//                 compile-time constants the compiler could fold away.
//          iters (int)
// Outputs: out   (T, one value per thread) — written so the work is live.

// @@body
// T is a template parameter (float or half); vec<T, 4> is Metal's generic
// 4-wide vector, i.e. float4 or half4.
using T4 = vec<T, 4>;
uint g = thread_position_in_grid.x;
T x = seed[g];
// Multiplier slightly below 1 and a small addend keep values bounded (no inf).
T4 b = T4(T(0.999));
T4 c = T4(T(0.001));
T4 a0 = T4(x), a1 = a0 + T(1), a2 = a0 + T(2), a3 = a0 + T(3);
T4 a4 = a0 + T(4), a5 = a0 + T(5), a6 = a0 + T(6), a7 = a0 + T(7);
for (int k = 0; k < iters; ++k) {
    a0 = fma(a0, b, c); a1 = fma(a1, b, c);
    a2 = fma(a2, b, c); a3 = fma(a3, b, c);
    a4 = fma(a4, b, c); a5 = fma(a5, b, c);
    a6 = fma(a6, b, c); a7 = fma(a7, b, c);
}
T4 s = (a0 + a1) + (a2 + a3) + (a4 + a5) + (a6 + a7);
out[g] = s.x + s.y + s.z + s.w;
