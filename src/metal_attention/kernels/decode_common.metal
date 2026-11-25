// decode_common.metal — helpers shared by the optimized decode kernels (Ch. 3).
//
// ONLINE SOFTMAX. To compute  out = sum_l p_l v_l  with  p_l = e^{s_l - M} / Z
// (M = max_l s_l, Z = sum_l e^{s_l - M}) in ONE pass over the keys, keep a
// running state (m, z, acc) over the keys seen so far:
//   m   = max score so far
//   z   = sum of e^{s - m} so far
//   acc = sum of e^{s - m} v so far          (a D-vector, unnormalized)
// When a new score s arrives with value row v:
//   m' = max(m, s);  c = e^{m - m'}  (rescales old terms to the new max)
//   z' = z c + e^{s - m'};   acc' = acc c + e^{s - m'} v
// At the end, out = acc / z. Chapter 3 proves this equals softmax exactly.
//
// MERGE. Two states over DISJOINT key sets combine the same way:
//   m = max(m1, m2); z = z1 e^{m1-m} + z2 e^{m2-m}; acc = acc1 e^{m1-m} + acc2 e^{m2-m}
// A state that saw no keys is (−inf, 0, 0), and e^{−inf − m} = 0 makes it a
// no-op — provided at least one state saw a key (m finite).

// @@header
// Lane `lane` of a SIMD-group owns elements [lane*E, lane*E + E) of a D-vector.
// For D = 128, E = 4: a SIMD-group covers one 128-element row with 32 lanes,
// and adjacent lanes read adjacent 4-element chunks: one coalesced row read.

// Rescale factor e^{m_old - m_new}; written so the very first update
// (m_old = -inf, m_new finite) gives exactly 0 rather than relying on
// e^{-inf} — and never computes (-inf) - (-inf) = NaN.
inline float rescale(float m_old, float m_new) {
    return m_old == -INFINITY ? 0.0f : metal::exp(m_old - m_new);
}
