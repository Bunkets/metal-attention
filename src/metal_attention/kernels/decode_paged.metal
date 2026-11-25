// decode_paged.metal — split-K decode attention reading K/V through a BLOCK TABLE.
//
// Same algorithm as decode_split_gqa_tg.metal (version 6, Ch. 3): split-K,
// GQA head chunks inside one threadgroup, online softmax, vector loads.
// What changes is only HOW the address of key l is found. In a contiguous
// cache, row l of KV head kvh of sequence b sits at a fixed stride:
//     ((b * Hkv + kvh) * L + l) * D
// In a paged cache it lives in whichever block the block table says:
//     blk  = block_table[b][l / BS]          (one extra dependent load)
//     addr = ((blk * Hkv + kvh) * BS + l % BS) * D
// Every sequence in the batch may have a different length (lengths[b]); a
// split that starts past the end of its sequence just reports "no keys"
// (m = -inf), which the merge rule ignores.
//
// Template: T, D, GROUP, HPT, BS (block size), VEC.
// Inputs:  q (B, Hq, D); k_pool, v_pool (NB, Hkv, BS, D);
//          block_table (B, MB) int32; lengths (B,) int32; Hq, MB, chunk (int); scale
// Outputs: part_m, part_z (B*Hq, S); part_acc (B*Hq, S, D) — merged by decode_merge.metal

// @@header
// @@include decode_common
constant constexpr uint MAX_SG = 8;

// @@body
constexpr int E = D / 32;
constexpr uint NCH = (GROUP + HPT - 1) / HPT;
uint n_splits = threadgroups_per_grid.y;
uint bkv = threadgroup_position_in_grid.x;
uint split = threadgroup_position_in_grid.y;
uint Hkv = uint(Hq) / uint(GROUP);
uint b = bkv / Hkv, kvh = bkv % Hkv;
uint lane = thread_index_in_simdgroup;
uint sg = simdgroup_index_in_threadgroup;
uint n_sg = simdgroups_per_threadgroup;
uint hc = sg % NCH;
uint team = sg / NCH;
uint n_team = n_sg / NCH;

uint L = uint(lengths[b]);
uint l_begin = split * uint(chunk);
uint l_end = metal::min(L, l_begin + uint(chunk));

uint h0 = kvh * uint(GROUP) + hc * HPT;
int n_h = metal::min(int(HPT), int(GROUP) - int(hc * HPT));
float qv[HPT][E];
for (int g = 0; g < HPT; ++g)
    for (int e = 0; e < E; ++e)
        qv[g][e] = g < n_h ? float(q[(b * uint(Hq) + h0 + g) * D + lane * E + e]) * scale : 0.0f;

float m[HPT], z[HPT], acc[HPT][E];
for (int g = 0; g < HPT; ++g) {
    m[g] = -INFINITY; z[g] = 0.0f;
    for (int e = 0; e < E; ++e) acc[g][e] = 0.0f;
}

uint table_row = b * uint(MB);
for (uint l = l_begin + team; l < l_end; l += n_team) {
    uint blk = uint(block_table[table_row + l / BS]);                 // the indirection
    uint off = ((blk * Hkv + kvh) * BS + l % BS) * D + lane * E;
    float kk[E], vv[E];
    if (VEC) {
        vec<T, E> kx = *reinterpret_cast<const device vec<T, E>*>(k_pool + off);
        vec<T, E> vx = *reinterpret_cast<const device vec<T, E>*>(v_pool + off);
        for (int e = 0; e < E; ++e) { kk[e] = float(kx[e]); vv[e] = float(vx[e]); }
    } else {
        for (int e = 0; e < E; ++e) { kk[e] = float(k_pool[off + e]); vv[e] = float(v_pool[off + e]); }
    }
    for (int g = 0; g < int(HPT); ++g) {   // compile-time bound: see bug #14
        float part = 0.0f;
        for (int e = 0; e < E; ++e) part += qv[g][e] * kk[e];
        float s = simd_sum(part);
        float m_new = metal::max(m[g], s);
        float c = rescale(m[g], m_new);
        float p = metal::exp(s - m_new);
        z[g] = z[g] * c + p;
        for (int e = 0; e < E; ++e) acc[g][e] = acc[g][e] * c + p * vv[e];
        m[g] = m_new;
    }
}

threadgroup float tg_m[MAX_SG], tg_z[MAX_SG], tg_acc[MAX_SG * D];
for (int g = 0; g < int(HPT); ++g) {
    if (lane == 0) { tg_m[sg] = m[g]; tg_z[sg] = z[g]; }
    for (int e = 0; e < E; ++e) tg_acc[sg * D + lane * E + e] = acc[g][e];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < NCH && g < n_h) {
        float M = -INFINITY;
        for (uint t = 0; t < n_team; ++t) M = metal::max(M, tg_m[t * NCH + sg]);
        float Z = 0.0f, o[E];
        for (int e = 0; e < E; ++e) o[e] = 0.0f;
        for (uint t = 0; t < n_team; ++t) {
            uint j = t * NCH + sg;
            float w = rescale(tg_m[j], M);
            Z += tg_z[j] * w;
            for (int e = 0; e < E; ++e) o[e] += tg_acc[j * D + lane * E + e] * w;
        }
        uint p_idx = (b * uint(Hq) + h0 + g) * n_splits + split;
        if (lane == 0) { part_m[p_idx] = M; part_z[p_idx] = Z; }
        for (int e = 0; e < E; ++e) part_acc[p_idx * D + lane * E + e] = o[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
