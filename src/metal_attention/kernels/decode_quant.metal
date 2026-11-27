// decode_quant.metal — split-K decode attention over an int8/int4 KV cache,
// with dequantization FUSED into the attention loop.
//
// Algorithm and thread layout: exactly version 6 of Chapter 3 (online
// softmax, split-K, GQA head chunks inside one threadgroup). The only change
// is what a lane does when it "loads its E elements of row l": instead of
// reading E half-precision numbers it reads E integer CODES (E bytes for
// int8, E/2 bytes for int4) plus the float16 scale and zero of the group
// those elements belong to, and computes  x = code * scale + zero  in
// registers. The decoded floats never touch memory. That is the point:
// decode attention is memory-bound (Ch. 2), so reading 2-3.5x fewer bytes
// should make it up to 2-3.5x faster, while the extra arithmetic is free.
//
// Row addressing (one "row" = one token of one KV head):
//   contiguous (PAGED = false): row = (b * Hkv + kvh) * cap + l
//   paged      (PAGED = true):  row = (block_table[b][l / BS] * Hkv + kvh) * BS + l % BS
// data[row * ROW_BYTES + byte], scale/zero[row * NG + group].
//
// Keys and values may use DIFFERENT widths (KBITS, VBITS): measured on a real
// model (Ch. 5), keys need 8 bits while values survive 4 (bug #20).
//
// Template: T (q/out dtype), D, GROUP, HPT, KBITS, VBITS (8 or 4), QG (quant group size,
//           a multiple of E so one lane's E elements share one group), PAGED, BS.
// Inputs:  q (B, Hq, D); kq (rows, D*KBITS/8), vq (rows, D*VBITS/8) uint8; ks, kz, vs, vz (rows, D/QG) half;
//          block_table (B, MB) int32; lengths (B,) int32; Hq, MB, cap, chunk (int); scale (float)
// Outputs: part_m, part_z (B*Hq, S); part_acc (B*Hq, S, D) — merged by decode_merge.metal

// @@header
// @@include decode_common
constant constexpr uint MAX_SG = 8;

// Decode E elements of one row, starting at element d0, into floats.
// The E codes of one lane are contiguous (E bytes for int8, E/2 for int4),
// so they are fetched with ONE vector load instead of E (or E/2) byte loads:
// with tiny codes, the number of load INSTRUCTIONS, not bytes, is the cost
// (Ch. 5, bug #21).
template <int BITS, int E>
inline void dequant_slice(const device uchar* data, uint row_bytes_off, uint d0,
                          float s, float z, thread float* out) {
    if (BITS == 8) {
        vec<uchar, E> c = *reinterpret_cast<const device vec<uchar, E>*>(data + row_bytes_off + d0);
        for (int e = 0; e < E; ++e) out[e] = float(c[e]) * s + z;
    } else if (E == 4) {
        // Two bytes = four 4-bit codes: element 2i in the low nibble, 2i+1 in the high.
        ushort w = *reinterpret_cast<const device ushort*>(data + row_bytes_off + d0 / 2);
        out[0] = float(w & 0xF) * s + z;
        out[1] = float((w >> 4) & 0xF) * s + z;
        out[2] = float((w >> 8) & 0xF) * s + z;
        out[3] = float(w >> 12) * s + z;
    } else {
        for (int e = 0; e < E; e += 2) {
            uchar byte = data[row_bytes_off + (d0 + e) / 2];
            out[e]     = float(byte & 0xF) * s + z;
            out[e + 1] = float(byte >> 4) * s + z;
        }
    }
}

// @@body
constexpr int E = D / 32;
constexpr uint NCH = (GROUP + HPT - 1) / HPT;
constexpr uint KROW_BYTES = D * KBITS / 8;
constexpr uint VROW_BYTES = D * VBITS / 8;
constexpr uint NG = D / QG;                      // quant groups per row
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

uint d0 = lane * E;
uint qgrp = d0 / QG;
for (uint l = l_begin + team; l < l_end; l += n_team) {
    uint row;
    if (PAGED) {
        uint blk = uint(block_table[b * uint(MB) + l / BS]);
        row = (blk * Hkv + kvh) * BS + l % BS;
    } else {
        row = (b * Hkv + kvh) * uint(cap) + l;
    }
    float kk[E], vv[E];
    dequant_slice<KBITS, E>(kq, row * KROW_BYTES, d0, float(ks[row * NG + qgrp]), float(kz[row * NG + qgrp]), kk);
    dequant_slice<VBITS, E>(vq, row * VROW_BYTES, d0, float(vs[row * NG + qgrp]), float(vz[row * NG + qgrp]), vv);
    for (int g = 0; g < int(HPT); ++g) {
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
