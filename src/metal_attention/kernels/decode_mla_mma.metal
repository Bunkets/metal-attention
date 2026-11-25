// decode_mla_mma.metal — MLA decode with SIMD-group MATRIX instructions.
//
// After absorption, MLA decode for one sequence is two small matrix products
// per tile of KT cached rows (Ch. 6):
//     S = Q~ K^T          (HG heads x KT keys;   inner dimension DC + DR = 576)
//     O = O * diag(corr) + P C     (HG x DC;     inner dimension KT)
// with an online-softmax step in between (P = exp(S * scale - m)). Every head
// reuses every row, so the arithmetic per byte grows with the head count:
// this is compute work, and the GPU's matrix unit is the tool for it.
//
// simdgroup_matrix<T, 8, 8> is an 8 x 8 tile held collectively by the 32
// lanes of a SIMD-group (2 elements per lane); simdgroup_multiply_accumulate
// computes D = A B + C on such tiles in one instruction sequence. Inputs are
// T (half/float); accumulators are float.
//
// One threadgroup = 8 SIMD-groups = one (batch, group of HG = 16 heads, split).
//   scores: SIMD-group s computes S tile (rows 8*(s/4).., keys 8*(s%4)..)
//   softmax: thread h < HG updates head h's running (m, z), writes P and corr
//   output: SIMD-group s owns O rows 8*(s%2).., columns 8*16*(s/2) .. +128
//           (16 accumulator tiles = 32 floats per lane)
// The cache must have at least ceil(L / KT) * KT rows (zero padding is fine):
// tiles never read outside the buffer; keys >= L are masked to -inf.
//
// Template: T, DC, DR, HG (= 16), KT (= 32).
// Inputs:  qa (B, H, DC+DR); ckv (B, Lcap, DC+DR); H, L, Lcap, chunk (int); scale (float)
// Outputs: part_m, part_z (B*H, S); part_acc (B*H, S, DC) float32

// @@header
// @@include decode_common

// @@body
constexpr int DK = DC + DR;
constexpr int OCOLS = DC / 8 / 4;             // accumulator tiles per SIMD-group (16 for DC = 512)
uint n_hg = uint(H) / HG;
uint b = threadgroup_position_in_grid.x / n_hg;
uint h0 = (threadgroup_position_in_grid.x % n_hg) * HG;
uint split = threadgroup_position_in_grid.y;
uint S_ = threadgroups_per_grid.y;
uint sg = simdgroup_index_in_threadgroup;
uint tid = thread_position_in_threadgroup.x;

uint l_begin = split * uint(chunk);
uint l_end = metal::min(uint(L), l_begin + uint(chunk));

threadgroup float Ssh[HG * KT];      // scores, then probabilities P
threadgroup float Dsh[2 * 64];       // diag(corr) for the two 8-row blocks
threadgroup float msh[HG], zsh[HG];
if (tid < HG) { msh[tid] = -INFINITY; zsh[tid] = 0.0f; }

simdgroup_matrix<float, 8, 8> O[OCOLS];
for (int i = 0; i < OCOLS; ++i) O[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
uint orb = sg % 2;                    // my O row block
uint ocb0 = (sg / 2) * OCOLS;         // my first O column tile

const device T* Q = qa + (b * uint(H) + h0) * DK;
const device T* C = ckv + b * uint(Lcap) * DK;
threadgroup_barrier(mem_flags::mem_threadgroup);

for (uint t0 = l_begin; t0 < l_end; t0 += KT) {
    // ---- S = Q~ K^T for this tile: one 8x8 tile per SIMD-group ----
    {
        uint rb = sg / 4, cb = sg % 4;
        simdgroup_matrix<float, 8, 8> Sacc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<T, 8, 8> A, Bt;
        for (int k = 0; k < DK; k += 8) {
            simdgroup_load(A, Q + rb * 8 * DK + k, DK);
            simdgroup_load(Bt, C + (t0 + cb * 8) * DK + k, DK, ulong2(0, 0), true);  // K^T block
            simdgroup_multiply_accumulate(Sacc, A, Bt, Sacc);
        }
        simdgroup_store(Sacc, Ssh + rb * 8 * KT + cb * 8, KT);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- online softmax per head row ----
    if (tid < HG) {
        uint n_valid = metal::min(uint(KT), l_end - t0);
        float m_old = msh[tid], m_new = m_old;
        for (uint j = 0; j < n_valid; ++j) m_new = metal::max(m_new, Ssh[tid * KT + j] * scale);
        float corr = rescale(m_old, m_new);
        float sum = 0.0f;
        for (uint j = 0; j < uint(KT); ++j) {
            float p = j < n_valid ? metal::exp(Ssh[tid * KT + j] * scale - m_new) : 0.0f;
            Ssh[tid * KT + j] = p;
            sum += p;
        }
        msh[tid] = m_new;
        zsh[tid] = zsh[tid] * corr + sum;
        // diag(corr) for this head's 8-row block
        uint blk = tid / 8, r = tid % 8;
        for (uint c = 0; c < 8; ++c) Dsh[blk * 64 + r * 8 + c] = (c == r) ? corr : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- O = diag(corr) O + P C ----
    {
        simdgroup_matrix<float, 8, 8> Dm, P;
        simdgroup_load(Dm, Dsh + orb * 64, 8);
        for (int i = 0; i < OCOLS; ++i) simdgroup_multiply(O[i], Dm, O[i]);
        simdgroup_matrix<T, 8, 8> Cm;
        for (int kk = 0; kk < KT; kk += 8) {
            simdgroup_load(P, Ssh + orb * 8 * KT + kk, KT);
            for (int i = 0; i < OCOLS; ++i) {
                simdgroup_load(Cm, C + (t0 + kk) * DK + (ocb0 + i) * 8, DK);
                simdgroup_multiply_accumulate(O[i], P, Cm, O[i]);
            }
        }
    }
    // Ssh / Dsh are rewritten by the next tile.
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// ---- write the unnormalized partial state ----
if (tid < HG) {
    uint p_idx = (b * uint(H) + h0 + tid) * S_ + split;
    part_m[p_idx] = msh[tid];
    part_z[p_idx] = zsh[tid];
}
device float* dst = part_acc + ((b * uint(H) + h0 + orb * 8) * S_ + split) * DC;
for (int i = 0; i < OCOLS; ++i) simdgroup_store(O[i], dst + (ocb0 + i) * 8, S_ * DC);
