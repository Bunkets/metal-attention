// decode_naive.metal — a straightforward decode-attention kernel.
//
// Decode = ONE new query token per sequence attends to the whole KV cache:
//   out[b, h, :] = sum_l p_l * V[b, kvh, l, :],
//   p = softmax_l( scale * q[b, h, :] · K[b, kvh, l, :] ),   kvh = h / (Hq / Hkv)
//
// One threadgroup computes one (batch, query-head) pair in three phases:
//   1. scores:  thread t computes the full D-long dot product for keys
//               l = t, t + T, t + 2T, ... and writes it to a scratch buffer
//               in DEVICE memory (it may be longer than threadgroup memory).
//   2. softmax: max and sum over the L scores (threadgroup reductions).
//   3. output:  thread d (< D) walks all L values accumulating p_l * V[l, d].
//
// This is correct and simple, and deliberately NOT optimized. Chapter 2
// explains why it is slow:
//   * phase 1 is uncoalesced: adjacent threads read keys D elements apart;
//   * the scores make a round trip through device memory;
//   * only B * Hq threadgroups exist (32 for one 32-head sequence), far too
//     few to keep a 10-core GPU's memory system busy at long L;
//   * phase 3 uses only D of the threadgroup's threads.
//
// Template: T (q/k/v dtype), D (head dim), GROUP (Hq / Hkv).
// Inputs:  q (B, Hq, D), k (B, Hkv, L, D), v (B, Hkv, L, D), Hq (int), L (int), scale (float)
// Outputs: out (B, Hq, D) of T;  scores (B, Hq, L) float32 scratch.

// @@header
// @@include reduce_common

// @@body
uint bh = threadgroup_position_in_grid.x;        // = b * Hq + h
uint t = thread_position_in_threadgroup.x;
uint T_ = threads_per_threadgroup.x;
// Recover b, h, and the KV head this query head shares (GQA).
uint n_heads_q = uint(Hq);
uint b = bh / n_heads_q;
uint h = bh % n_heads_q;
uint kvh = h / uint(GROUP);
uint n_heads_kv = n_heads_q / uint(GROUP);

uint q_off = bh * uint(D);
uint kv_off = (b * n_heads_kv + kvh) * uint(L) * uint(D);
uint s_off = bh * uint(L);
threadgroup float buf[32];

// Phase 1: scores. Each thread owns whole keys (strided over l).
float local_max = -INFINITY;
for (uint l = t; l < uint(L); l += T_) {
    float dot = 0.0f;
    for (uint d = 0; d < uint(D); ++d) {
        dot += float(q[q_off + d]) * float(k[kv_off + l * uint(D) + d]);
    }
    dot *= scale;
    scores[s_off + l] = dot;
    local_max = metal::max(local_max, dot);
}
float m = threadgroup_reduce<OP_MAX>(local_max, buf, t, thread_index_in_simdgroup,
                                     simdgroup_index_in_threadgroup, simdgroups_per_threadgroup);

// Phase 2: softmax denominator. Each thread re-reads only the scores IT
// wrote, so no cross-thread visibility is needed yet.
float local_sum = 0.0f;
for (uint l = t; l < uint(L); l += T_) {
    local_sum += metal::exp(scores[s_off + l] - m);
}
float denom = threadgroup_reduce<OP_SUM>(local_sum, buf, t, thread_index_in_simdgroup,
                                         simdgroup_index_in_threadgroup, simdgroups_per_threadgroup);

// Phase 3 reads scores written by OTHER threads: make device-memory writes
// from phase 1 visible to the whole threadgroup first.
threadgroup_barrier(mem_flags::mem_device);
for (uint d = t; d < uint(D); d += T_) {
    float acc = 0.0f;
    for (uint l = 0; l < uint(L); ++l) {
        float p = metal::exp(scores[s_off + l] - m);
        acc += p * float(v[kv_off + l * uint(D) + d]);
    }
    out[q_off + d] = static_cast<T>(acc / denom);
}
