// decode_mla.metal — Multi-head Latent Attention decode on the COMPRESSED cache.
//
// After weight absorption (Ch. 6), MLA decode is attention in which ALL H
// query heads share ONE "KV head" whose
//     key row  = [c_j ; kr_j]   (DC + DR numbers, e.g. 512 + 64 = 576)
//     value row = c_j            (the first DC numbers of the same row!)
// and the query of head h is the absorbed q~_h = [W_UK[h]^T qn_h ; qr_h].
//
// With H heads sharing every row, reading a row from DRAM once per head would
// multiply traffic by H (Ch. 3, bug #11). So a threadgroup holds ALL heads:
//   * it copies a TILE of key rows from device memory into THREADGROUP memory
//     with all of its threads cooperating (one DRAM read per row);
//   * SIMD-group s then serves head(s) s, s + NSG, ... reading the tile from
//     threadgroup memory. Lane i owns latent elements [16i, 16i+16) (for
//     DC = 512) and RoPE elements [DC + 2i, DC + 2i + 2): it loads its 16
//     latent numbers ONCE per key and uses them both for the score (as part
//     of the key) and for the output accumulation (as the value).
// Split-K over keys as in Ch. 3: partial states are merged by decode_merge.metal
// with D = DC. The output is the LATENT result  sum_j p_hj c_j  (B, H, DC);
// the caller multiplies by W_UV (MLX matmul) to get per-head outputs.
//
// Template: T (dtype), DC, DR (multiples of 32), H (query heads), HPS (heads per
//           SIMD-group), TILE (keys per staged tile).
// Inputs:  qa (B, H, DC+DR); ckv (B, L, DC+DR); L, chunk (int); scale (float)
// Outputs: part_m, part_z (B*H, S); part_acc (B*H, S, DC) float32

// @@header
// @@include decode_common

// @@body
constexpr int DK = DC + DR;
constexpr int EC = DC / 32;          // latent elements per lane
constexpr int ER = DR / 32;          // RoPE elements per lane
uint b = threadgroup_position_in_grid.x;
uint split = threadgroup_position_in_grid.y;
uint n_splits = threadgroups_per_grid.y;
uint lane = thread_index_in_simdgroup;
uint sg = simdgroup_index_in_threadgroup;
uint n_sg = simdgroups_per_threadgroup;
uint tid = thread_position_in_threadgroup.x;
uint n_threads = threads_per_threadgroup.x;

uint l_begin = split * uint(chunk);
uint l_end = metal::min(uint(L), l_begin + uint(chunk));

// This SIMD-group's heads: sg, sg + n_sg, ... (at most HPS of them).
float qc[HPS][EC], qr[HPS][ER];
float m[HPS], z[HPS], acc[HPS][EC];
for (int j = 0; j < HPS; ++j) {
    uint h = sg + j * n_sg;
    bool ok = h < uint(H);
    for (int e = 0; e < EC; ++e) qc[j][e] = ok ? float(qa[(b * H + h) * DK + lane * EC + e]) * scale : 0.0f;
    for (int e = 0; e < ER; ++e) qr[j][e] = ok ? float(qa[(b * H + h) * DK + DC + lane * ER + e]) * scale : 0.0f;
    m[j] = -INFINITY; z[j] = 0.0f;
    for (int e = 0; e < EC; ++e) acc[j][e] = 0.0f;
}

threadgroup T tile[TILE * DK];
const device T* rows = ckv + b * uint(L) * DK;
for (uint t0 = l_begin; t0 < l_end; t0 += TILE) {
    uint n_keys = metal::min(uint(TILE), l_end - t0);
    // Cooperative, coalesced copy of n_keys contiguous rows into threadgroup memory.
    for (uint i = tid; i < n_keys * DK; i += n_threads) tile[i] = rows[t0 * DK + i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint kk = 0; kk < n_keys; ++kk) {
        threadgroup const T* row = tile + kk * DK;
        float c[EC], r[ER];
        for (int e = 0; e < EC; ++e) c[e] = float(row[lane * EC + e]);
        for (int e = 0; e < ER; ++e) r[e] = float(row[DC + lane * ER + e]);
        for (int j = 0; j < HPS; ++j) {
            float part = 0.0f;
            for (int e = 0; e < EC; ++e) part += qc[j][e] * c[e];
            for (int e = 0; e < ER; ++e) part += qr[j][e] * r[e];
            float s = simd_sum(part);
            float m_new = metal::max(m[j], s);
            float cr = rescale(m[j], m_new);
            float p = metal::exp(s - m_new);
            z[j] = z[j] * cr + p;
            for (int e = 0; e < EC; ++e) acc[j][e] = acc[j][e] * cr + p * c[e];   // value = latent row
            m[j] = m_new;
        }
    }
    // Everyone must finish reading this tile before it is overwritten.
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

for (int j = 0; j < HPS; ++j) {
    uint h = sg + j * n_sg;
    if (h < uint(H)) {
        uint p_idx = (b * H + h) * n_splits + split;
        if (lane == 0) { part_m[p_idx] = m[j]; part_z[p_idx] = z[j]; }
        for (int e = 0; e < EC; ++e) part_acc[p_idx * DC + lane * EC + e] = acc[j][e];
    }
}
