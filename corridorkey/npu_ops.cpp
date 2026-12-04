// High-performance AVX-512 + OpenMP host operators & NPU2 packers for CorridorKey 2.0
// Build (MSVC): cl /O2 /arch:AVX512 /openmp /LD /EHsc /Fe:corridorkey/npu_ops.dll corridorkey/npu_ops.cpp

#include <immintrin.h>
#include <omp.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <vector>

#ifdef _WIN32
#define CK_EXPORT extern "C" __declspec(dllexport)
#else
#define CK_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace {

static inline __m512 bf16_to_f32_16(const uint16_t* p) {
    __m256i h = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    __m512i u = _mm512_slli_epi32(_mm512_cvtepu16_epi32(h), 16);
    return _mm512_castsi512_ps(u);
}

static inline void f32_to_bf16_16(uint16_t* dst, __m512 v) {
    __m512i u = _mm512_castps_si512(v);
    __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1));
    __m512i bias = _mm512_add_epi32(_mm512_set1_epi32(0x7FFF), lsb);
    __m512i rounded = _mm512_srli_epi32(_mm512_add_epi32(u, bias), 16);
    __m256i out = _mm512_cvtepi32_epi16(rounded);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), out);
}

static inline __m256 bf16_to_f32_8(const uint16_t* p) {
    __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    __m256i u = _mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16);
    return _mm256_castsi256_ps(u);
}

static inline uint16_t f32_to_bf16_scalar(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

static inline float bf16_to_f32_scalar(uint16_t h) {
    uint32_t u = static_cast<uint32_t>(h) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// Fast accurate AVX-512 exp(x) for SiLU (~1e-6 relative accuracy)
static inline __m512 fast_exp_ps_16(__m512 x) {
    const __m512 lo = _mm512_set1_ps(-88.0f);
    const __m512 hi = _mm512_set1_ps(88.0f);
    x = _mm512_max_ps(_mm512_min_ps(x, hi), lo);
    const __m512 log2e = _mm512_set1_ps(1.44269504088896341f);
    const __m512 ln2_hi = _mm512_set1_ps(0.693359375f);
    const __m512 ln2_lo = _mm512_set1_ps(-2.12194440e-4f);
    __m512 fx = _mm512_roundscale_ps(_mm512_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(fx, ln2_hi, x);
    r = _mm512_fnmadd_ps(fx, ln2_lo, r);
    // Degree-5 polynomial for exp(r) on [-ln2/2, ln2/2]
    __m512 p = _mm512_set1_ps(1.9875691500e-4f);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.3981999507e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.3334519073e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.1665795894e-2f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.6666665459e-1f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(5.0000001201e-1f));
    p = _mm512_fmadd_ps(p, _mm512_mul_ps(r, r), _mm512_add_ps(r, _mm512_set1_ps(1.0f)));
    __m512i k = _mm512_cvtps_epi32(fx);
    __m512i pow2k = _mm512_slli_epi32(_mm512_add_epi32(k, _mm512_set1_epi32(127)), 23);
    return _mm512_mul_ps(p, _mm512_castsi512_ps(pow2k));
}

static inline __m512 fast_silu_16(__m512 x) {
    __m512 neg_x = _mm512_sub_ps(_mm512_setzero_ps(), x);
    __m512 denom = _mm512_add_ps(_mm512_set1_ps(1.0f), fast_exp_ps_16(neg_x));
    return _mm512_div_ps(x, denom);
}

// Encode 8 float32 values into 9-byte bfp16ebs8 block (matching aie.utils.bfp.encode(..., rounding="conv_even"))
static inline void encode_bfp16ebs8_8f(__m256 v, uint8_t* dst) {
    __m256i bits = _mm256_castps_si256(v);
    __m256i exp = _mm256_and_si256(_mm256_srli_epi32(bits, 23), _mm256_set1_epi32(0xFF));
    __m128i e_lo = _mm256_castsi256_si128(exp);
    __m128i e_hi = _mm256_extracti128_si256(exp, 1);
    __m128i m = _mm_max_epi32(e_lo, e_hi);
    m = _mm_max_epi32(m, _mm_shuffle_epi32(m, _MM_SHUFFLE(1, 0, 3, 2)));
    m = _mm_max_epi32(m, _mm_shuffle_epi32(m, _MM_SHUFFLE(2, 3, 0, 1)));
    int max_exp = _mm_cvtsi128_si32(m);
    if (max_exp == 0) {
        std::memset(dst, 0, 9);
        return;
    }
    float scale_inv;
    if (max_exp >= 7 && max_exp <= 253) {
        uint32_t sbits = static_cast<uint32_t>(260 - max_exp) << 23;
        std::memcpy(&scale_inv, &sbits, 4);
    } else {
        scale_inv = std::ldexp(1.0f, 133 - max_exp);
    }
    __m256 scaled = _mm256_mul_ps(v, _mm256_set1_ps(scale_inv));
    __m256i q = _mm256_cvtps_epi32(scaled);
    q = _mm256_min_epi32(_mm256_max_epi32(q, _mm256_set1_epi32(-128)), _mm256_set1_epi32(127));
    __m128i q8 = _mm256_cvtepi32_epi8(q);
    dst[0] = static_cast<uint8_t>(max_exp);
    int64_t mant8 = _mm_cvtsi128_si64(q8);
    std::memcpy(dst + 1, &mant8, 8);
}

static inline void transpose_8x8_ps(__m256& r0, __m256& r1, __m256& r2, __m256& r3,
                                    __m256& r4, __m256& r5, __m256& r6, __m256& r7) {
    __m256 t0 = _mm256_unpacklo_ps(r0, r1);
    __m256 t1 = _mm256_unpackhi_ps(r0, r1);
    __m256 t2 = _mm256_unpacklo_ps(r2, r3);
    __m256 t3 = _mm256_unpackhi_ps(r2, r3);
    __m256 t4 = _mm256_unpacklo_ps(r4, r5);
    __m256 t5 = _mm256_unpackhi_ps(r4, r5);
    __m256 t6 = _mm256_unpacklo_ps(r6, r7);
    __m256 t7 = _mm256_unpackhi_ps(r6, r7);
    __m256 s0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
    __m256 s1 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
    __m256 s2 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
    __m256 s3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
    __m256 s4 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(1, 0, 1, 0));
    __m256 s5 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(3, 2, 3, 2));
    __m256 s6 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(1, 0, 1, 0));
    __m256 s7 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(3, 2, 3, 2));
    r0 = _mm256_permute2f128_ps(s0, s4, 0x20);
    r1 = _mm256_permute2f128_ps(s1, s5, 0x20);
    r2 = _mm256_permute2f128_ps(s2, s6, 0x20);
    r3 = _mm256_permute2f128_ps(s3, s7, 0x20);
    r4 = _mm256_permute2f128_ps(s0, s4, 0x31);
    r5 = _mm256_permute2f128_ps(s1, s5, 0x31);
    r6 = _mm256_permute2f128_ps(s2, s6, 0x31);
    r7 = _mm256_permute2f128_ps(s3, s7, 0x31);
}

static inline int reflect_idx(int i, int n) {
    if (i < 0) return -i;
    if (i >= n) return 2 * n - 2 - i;
    return i;
}

static inline int replicate_idx(int i, int n) {
    if (i < 0) return 0;
    if (i >= n) return n - 1;
    return i;
}

static inline int pad_idx(int i, int n, bool use_reflect) {
    return use_reflect ? reflect_idx(i, n) : replicate_idx(i, n);
}

}  // namespace

// ---------------------------------------------------------------------------
// 1. Pack PyTorch nn.Linear weight (N, K) float32 into column-contiguous ATB
//    bfp16ebs8 buffer (K_pad % 64 == 0, N_pad % 1024 == 0).
// ---------------------------------------------------------------------------
CK_EXPORT void pack_b_atb_bfp16_f32(
    const float* W_nk, uint8_t* dst,
    int K, int N, int K_pad, int N_pad)
{
    const int col_blocks = N_pad / 1024;
    const int k_tiles = K_pad / 64;
    // Per-column bytes: col_blocks * k_tiles * 8 * 8 * 2 * 8 * 9 = col_blocks * k_tiles * 9216
    const int64_t tile_bytes = 9216;
    const int64_t total_jobs = static_cast<int64_t>(8) * col_blocks * k_tiles;

    #pragma omp parallel for schedule(static)
    for (int64_t job = 0; job < total_jobs; ++job) {
        int col = static_cast<int>(job / (col_blocks * k_tiles));
        int rem = static_cast<int>(job % (col_blocks * k_tiles));
        int cb = rem / k_tiles;
        int l1_k = rem % k_tiles;
        uint8_t* out = dst + job * tile_bytes;

        for (int sb_n = 0; sb_n < 8; ++sb_n) {
            for (int bk = 0; bk < 8; ++bk) {
                int k_base = l1_k * 64 + bk * 8;
                for (int b_in_sb = 0; b_in_sb < 2; ++b_in_sb) {
                    int n_base = (((cb * 8 + col) * 8 + sb_n) * 2 + b_in_sb) * 8;
                    for (int c8 = 0; c8 < 8; ++c8) {
                        int n_idx = n_base + c8;
                        if (n_idx >= N || k_base >= K) {
                            std::memset(out, 0, 9);
                        } else if (k_base + 8 <= K) {
                            __m256 v = _mm256_loadu_ps(W_nk + static_cast<int64_t>(n_idx) * K + k_base);
                            encode_bfp16ebs8_8f(v, out);
                        } else {
                            alignas(32) float tmp[8] = {0};
                            int valid = K - k_base;
                            for (int r = 0; r < valid; ++r) {
                                tmp[r] = W_nk[static_cast<int64_t>(n_idx) * K + k_base + r];
                            }
                            encode_bfp16ebs8_8f(_mm256_load_ps(tmp), out);
                        }
                        out += 9;
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Pack Q (H_grp, Q, D) BF16 -> FlashAttention v4 bfp16ebs8 (8 cols)
//    Layout: (col=8, wave, row=4, qp=bq/16, d8=D_pad/8, pair=2, q_in=8, d_in=8)
// ---------------------------------------------------------------------------
CK_EXPORT void pack_q_attn_v4_bf16(
    const uint16_t* q_bf16, uint8_t* dst,
    int H_grp, int Q, int D, int D_pad, int bq, float scale,
    int q_start, int q_len)
{
    const int ROWS = 4;
    const int waves = (q_len + ROWS * bq - 1) / (ROWS * bq);
    const int Q16 = bq / 16;
    const int D8 = D_pad / 8;
    const int64_t q_tile_bytes = static_cast<int64_t>(bq) * D_pad * 9 / 8;
    const int64_t total_jobs = static_cast<int64_t>(8) * waves * ROWS;
    const __m256 vscale = _mm256_set1_ps(scale);

    #pragma omp parallel for schedule(static)
    for (int64_t job = 0; job < total_jobs; ++job) {
        int col = static_cast<int>(job / (waves * ROWS));
        int rem = static_cast<int>(job % (waves * ROWS));
        int wv = rem / ROWS;
        int rw = rem % ROWS;
        uint8_t* out = dst + job * q_tile_bytes;

        if (col >= H_grp) {
            std::memset(out, 0, q_tile_bytes);
            continue;
        }
        const uint16_t* q_head = q_bf16 + static_cast<int64_t>(col) * Q * D;
        const int q_tile_base = q_start + (wv * ROWS + rw) * bq;

        for (int qp = 0; qp < Q16; ++qp) {
            for (int d8 = 0; d8 < D8; ++d8) {
                int d_base = d8 * 8;
                for (int pair = 0; pair < 2; ++pair) {
                    int q_blk_base = q_tile_base + (qp * 2 + pair) * 8;
                    for (int qi = 0; qi < 8; ++qi) {
                        int q_idx = q_blk_base + qi;
                        if (q_idx >= q_start + q_len || q_idx >= Q || d_base >= D) {
                            std::memset(out, 0, 9);
                        } else if (d_base + 8 <= D) {
                            __m256 v = _mm256_mul_ps(bf16_to_f32_8(q_head + static_cast<int64_t>(q_idx) * D + d_base), vscale);
                            encode_bfp16ebs8_8f(v, out);
                        } else {
                            alignas(32) float tmp[8] = {0};
                            int valid = D - d_base;
                            for (int di = 0; di < valid; ++di) {
                                tmp[di] = bf16_to_f32_scalar(q_head[static_cast<int64_t>(q_idx) * D + d_base + di]) * scale;
                            }
                            encode_bfp16ebs8_8f(_mm256_load_ps(tmp), out);
                        }
                        out += 9;
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Pack K, V (H_grp, K, D) BF16 -> FlashAttention v4 bfp16ebs8 (8 cols)
//    Per (col, kb): K=(kp=4, d8, pair=2, k8, d8) + V=(dp=D8/2, k8=8, pair=2, d8, k8)
// ---------------------------------------------------------------------------
CK_EXPORT void pack_kv_attn_v4_bf16(
    const uint16_t* k_bf16, const uint16_t* v_bf16, uint8_t* dst,
    int H_grp, int K, int D, int D_pad)
{
    const int BK = 64;
    const int K8 = 8;
    const int K16 = 4;
    const int D8 = D_pad / 8;
    const int D16 = D8 / 2;
    const int k_blocks = (K + BK - 1) / BK;
    const int64_t half_bytes = static_cast<int64_t>(BK) * D_pad * 9 / 8;
    const int64_t kv_tile_bytes = 2 * half_bytes;
    const int64_t total_jobs = static_cast<int64_t>(8) * k_blocks;

    #pragma omp parallel for schedule(static)
    for (int64_t job = 0; job < total_jobs; ++job) {
        int col = static_cast<int>(job / k_blocks);
        int kb = static_cast<int>(job % k_blocks);
        uint8_t* out = dst + job * kv_tile_bytes;

        if (col >= H_grp) {
            std::memset(out, 0, kv_tile_bytes);
            continue;
        }
        const uint16_t* k_head = k_bf16 + static_cast<int64_t>(col) * K * D;
        const uint16_t* v_head = v_bf16 + static_cast<int64_t>(col) * K * D;
        const int k_tile_base = kb * BK;

        // K half
        uint8_t* out_k = out;
        for (int kp = 0; kp < K16; ++kp) {
            for (int d8 = 0; d8 < D8; ++d8) {
                int d_base = d8 * 8;
                for (int pair = 0; pair < 2; ++pair) {
                    int k_blk_base = k_tile_base + (kp * 2 + pair) * 8;
                    for (int ki = 0; ki < 8; ++ki) {
                        int k_idx = k_blk_base + ki;
                        if (k_idx >= K || d_base >= D) {
                            std::memset(out_k, 0, 9);
                        } else if (d_base + 8 <= D) {
                            encode_bfp16ebs8_8f(bf16_to_f32_8(k_head + static_cast<int64_t>(k_idx) * D + d_base), out_k);
                        } else {
                            alignas(32) float tmp[8] = {0};
                            int valid = D - d_base;
                            for (int di = 0; di < valid; ++di) {
                                tmp[di] = bf16_to_f32_scalar(k_head[static_cast<int64_t>(k_idx) * D + d_base + di]);
                            }
                            encode_bfp16ebs8_8f(_mm256_load_ps(tmp), out_k);
                        }
                        out_k += 9;
                    }
                }
            }
        }

        // V half (transposed 8x8 blocks so shared exponent is along K)
        uint8_t* out_v = out + half_bytes;
        for (int dp = 0; dp < D16; ++dp) {
            for (int k8 = 0; k8 < K8; ++k8) {
                int k_blk_base = k_tile_base + k8 * 8;
                for (int pair = 0; pair < 2; ++pair) {
                    int d_base = (dp * 2 + pair) * 8;
                    __m256 rows[8];
                    if (k_blk_base + 8 <= K && d_base + 8 <= D) {
                        for (int ki = 0; ki < 8; ++ki) {
                            rows[ki] = bf16_to_f32_8(v_head + static_cast<int64_t>(k_blk_base + ki) * D + d_base);
                        }
                    } else {
                        for (int ki = 0; ki < 8; ++ki) {
                            int k_idx = k_blk_base + ki;
                            if (k_idx >= K || d_base >= D) {
                                rows[ki] = _mm256_setzero_ps();
                            } else if (d_base + 8 <= D) {
                                rows[ki] = bf16_to_f32_8(v_head + static_cast<int64_t>(k_idx) * D + d_base);
                            } else {
                                alignas(32) float tmp[8] = {0};
                                int valid = D - d_base;
                                for (int di = 0; di < valid; ++di) {
                                    tmp[di] = bf16_to_f32_scalar(v_head[static_cast<int64_t>(k_idx) * D + d_base + di]);
                                }
                                rows[ki] = _mm256_load_ps(tmp);
                            }
                        }
                    }
                    transpose_8x8_ps(rows[0], rows[1], rows[2], rows[3], rows[4], rows[5], rows[6], rows[7]);
                    for (int di = 0; di < 8; ++di) {
                        encode_bfp16ebs8_8f(rows[di], out_v);
                        out_v += 9;
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Copy / pad BF16 (M, K) -> (M_pad, K_pad)
// ---------------------------------------------------------------------------
CK_EXPORT void copy_pad_bf16(
    const uint16_t* src, uint16_t* dst,
    int M, int K, int M_pad, int K_pad)
{
    if (K == K_pad) {
        const int64_t n_elems = static_cast<int64_t>(M) * K;
        #pragma omp parallel for schedule(static)
        for (int m = 0; m < M; ++m) {
            std::memcpy(dst + static_cast<int64_t>(m) * K,
                        src + static_cast<int64_t>(m) * K,
                        static_cast<size_t>(K) * 2);
        }
        if (M_pad > M) {
            std::memset(dst + n_elems, 0, static_cast<size_t>(M_pad - M) * K_pad * 2);
        }
        return;
    }
    #pragma omp parallel for schedule(static)
    for (int m = 0; m < M_pad; ++m) {
        uint16_t* drow = dst + static_cast<int64_t>(m) * K_pad;
        if (m < M) {
            std::memcpy(drow, src + static_cast<int64_t>(m) * K, static_cast<size_t>(K) * 2);
            std::memset(drow + K, 0, static_cast<size_t>(K_pad - K) * 2);
        } else {
            std::memset(drow, 0, static_cast<size_t>(K_pad) * 2);
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Copy / unpad BF16 (M, N_pad) -> (M, N) with optional FP32 bias add
// ---------------------------------------------------------------------------
CK_EXPORT void copy_unpad_bias_bf16(
    const uint16_t* src, uint16_t* dst, const float* bias,
    int M, int N, int N_pad)
{
    if (bias == nullptr) {
        #pragma omp parallel for schedule(static)
        for (int m = 0; m < M; ++m) {
            std::memcpy(dst + static_cast<int64_t>(m) * N,
                        src + static_cast<int64_t>(m) * N_pad,
                        static_cast<size_t>(N) * 2);
        }
        return;
    }
    #pragma omp parallel for schedule(static)
    for (int m = 0; m < M; ++m) {
        const uint16_t* srow = src + static_cast<int64_t>(m) * N_pad;
        uint16_t* drow = dst + static_cast<int64_t>(m) * N;
        int n = 0;
        for (; n + 16 <= N; n += 16) {
            __m512 v = _mm512_add_ps(bf16_to_f32_16(srow + n), _mm512_loadu_ps(bias + n));
            f32_to_bf16_16(drow + n, v);
        }
        for (; n < N; ++n) {
            drow[n] = f32_to_bf16_scalar(bf16_to_f32_scalar(srow[n]) + bias[n]);
        }
    }
}

// ---------------------------------------------------------------------------
// 6. Fused SwiGLU activation + unpad + bias from [gate | up] (M, N_pad) -> (M, H_pad)
//    Writes directly into dst (can be next NPU GEMM's A BO with K_pad = H_pad!).
// ---------------------------------------------------------------------------
CK_EXPORT void swiglu_unpad_bf16(
    const uint16_t* src_gu, uint16_t* dst,
    const float* bias_gate, const float* bias_up,
    int M, int H, int N_pad, int M_dst, int H_dst)
{
    #pragma omp parallel for schedule(static)
    for (int m = 0; m < M_dst; ++m) {
        uint16_t* drow = dst + static_cast<int64_t>(m) * H_dst;
        if (m >= M) {
            std::memset(drow, 0, static_cast<size_t>(H_dst) * 2);
            continue;
        }
        const uint16_t* g_row = src_gu + static_cast<int64_t>(m) * N_pad;
        const uint16_t* u_row = g_row + H;
        int h = 0;
        for (; h + 16 <= H; h += 16) {
            __m512 g = bf16_to_f32_16(g_row + h);
            __m512 u = bf16_to_f32_16(u_row + h);
            if (bias_gate) g = _mm512_add_ps(g, _mm512_loadu_ps(bias_gate + h));
            if (bias_up)   u = _mm512_add_ps(u, _mm512_loadu_ps(bias_up + h));
            f32_to_bf16_16(drow + h, _mm512_mul_ps(fast_silu_16(g), u));
        }
        for (; h < H; ++h) {
            float g = bf16_to_f32_scalar(g_row[h]) + (bias_gate ? bias_gate[h] : 0.0f);
            float u = bf16_to_f32_scalar(u_row[h]) + (bias_up ? bias_up[h] : 0.0f);
            float sg = g / (1.0f + std::exp(-g));
            drow[h] = f32_to_bf16_scalar(sg * u);
        }
        if (H_dst > H) {
            std::memset(drow + H, 0, static_cast<size_t>(H_dst - H) * 2);
        }
    }
}

// ---------------------------------------------------------------------------
// 7. Fused AVX-512 OpenMP RMSNorm: (N, C) BF16 -> (N, C) BF16
// ---------------------------------------------------------------------------
CK_EXPORT void rmsnorm_bf16(
    const uint16_t* src, uint16_t* dst, const float* weight,
    int N, int C, float eps)
{
    const float inv_c = 1.0f / static_cast<float>(C);
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N; ++i) {
        const uint16_t* srow = src + static_cast<int64_t>(i) * C;
        uint16_t* drow = dst + static_cast<int64_t>(i) * C;
        __m512 acc0 = _mm512_setzero_ps();
        __m512 acc1 = _mm512_setzero_ps();
        int c = 0;
        for (; c + 32 <= C; c += 32) {
            __m512 v0 = bf16_to_f32_16(srow + c);
            __m512 v1 = bf16_to_f32_16(srow + c + 16);
            acc0 = _mm512_fmadd_ps(v0, v0, acc0);
            acc1 = _mm512_fmadd_ps(v1, v1, acc1);
        }
        float sum = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
        for (; c + 16 <= C; c += 16) {
            __m512 v = bf16_to_f32_16(srow + c);
            sum += _mm512_reduce_add_ps(_mm512_mul_ps(v, v));
        }
        for (; c < C; ++c) {
            float v = bf16_to_f32_scalar(srow[c]);
            sum += v * v;
        }
        float inv_rms = 1.0f / std::sqrt(sum * inv_c + eps);
        __m512 vscale = _mm512_set1_ps(inv_rms);
        c = 0;
        if (weight) {
            for (; c + 16 <= C; c += 16) {
                __m512 v = bf16_to_f32_16(srow + c);
                __m512 w = _mm512_loadu_ps(weight + c);
                f32_to_bf16_16(drow + c, _mm512_mul_ps(_mm512_mul_ps(v, vscale), w));
            }
            for (; c < C; ++c) {
                drow[c] = f32_to_bf16_scalar(bf16_to_f32_scalar(srow[c]) * inv_rms * weight[c]);
            }
        } else {
            for (; c + 16 <= C; c += 16) {
                __m512 v = bf16_to_f32_16(srow + c);
                f32_to_bf16_16(drow + c, _mm512_mul_ps(v, vscale));
            }
            for (; c < C; ++c) {
                drow[c] = f32_to_bf16_scalar(bf16_to_f32_scalar(srow[c]) * inv_rms);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 8. Fused DepthwiseSwiGLU2D in NHWC:
//    u = RMSNorm(x) -> reflect/replicate pad(3) -> dual 7x7 depthwise conv
//    -> val * silu(gate) * gamma (+ x if add_residual) -> out
//    w_val_kc, w_gate_kc: pre-packed (49, C) float32!
//    u_scratch: caller-provided scratch buffer of at least (H * W * C) uint16_t
// ---------------------------------------------------------------------------
CK_EXPORT void dwconv7x7_swiglu_nhwc_bf16(
    const uint16_t* x, uint16_t* out, uint16_t* u_scratch,
    const float* norm_w, float norm_eps,
    const float* w_val_kc, const float* b_val,
    const float* w_gate_kc, const float* b_gate,
    const float* gamma,
    int B, int H, int W, int C, int add_residual)
{
    const bool use_reflect = (H > 3 && W > 3);
    const int64_t hw = static_cast<int64_t>(H) * W;
    const int64_t img_stride = hw * C;

    // Precompute padded index tables for rows and cols
    std::vector<int> h_idx(H + 6), w_idx(W + 6);
    for (int i = 0; i < H + 6; ++i) h_idx[i] = pad_idx(i - 3, H, use_reflect);
    for (int i = 0; i < W + 6; ++i) w_idx[i] = pad_idx(i - 3, W, use_reflect);

    for (int b = 0; b < B; ++b) {
        const uint16_t* xb = x + b * img_stride;
        uint16_t* ob = out + b * img_stride;

        // Pass 1: RMSNorm into u_scratch (only 1 image at a time -> L3/RAM friendly)
        rmsnorm_bf16(xb, u_scratch, norm_w, static_cast<int>(hw), C, norm_eps);

        // Pass 2: Dual 7x7 NHWC depthwise conv tiled by 64 channels (L1-resident weights!)
        const int c_tiles = (C + 63) / 64;
        const int total_tasks = H * c_tiles;

        #pragma omp parallel for schedule(static)
        for (int task = 0; task < total_tasks; ++task) {
            int h = task / c_tiles;
            int ct = task % c_tiles;
            int c0 = ct * 64;
            int c_rem = std::min(64, C - c0);

            const uint16_t* row_ptrs[7];
            for (int kh = 0; kh < 7; ++kh) {
                row_ptrs[kh] = u_scratch + static_cast<int64_t>(h_idx[h + kh]) * W * C + c0;
            }

            if (c_rem == 64) {
                __m512 bv0 = _mm512_loadu_ps(b_val + c0);
                __m512 bv1 = _mm512_loadu_ps(b_val + c0 + 16);
                __m512 bv2 = _mm512_loadu_ps(b_val + c0 + 32);
                __m512 bv3 = _mm512_loadu_ps(b_val + c0 + 48);
                __m512 bg0 = _mm512_loadu_ps(b_gate + c0);
                __m512 bg1 = _mm512_loadu_ps(b_gate + c0 + 16);
                __m512 bg2 = _mm512_loadu_ps(b_gate + c0 + 32);
                __m512 bg3 = _mm512_loadu_ps(b_gate + c0 + 48);
                __m512 gm0 = _mm512_loadu_ps(gamma + c0);
                __m512 gm1 = _mm512_loadu_ps(gamma + c0 + 16);
                __m512 gm2 = _mm512_loadu_ps(gamma + c0 + 32);
                __m512 gm3 = _mm512_loadu_ps(gamma + c0 + 48);

                for (int w = 0; w < W; ++w) {
                    __m512 av0 = bv0, av1 = bv1, av2 = bv2, av3 = bv3;
                    __m512 ag0 = bg0, ag1 = bg1, ag2 = bg2, ag3 = bg3;

                    for (int kh = 0; kh < 7; ++kh) {
                        const uint16_t* rptr = row_ptrs[kh];
                        for (int kw = 0; kw < 7; ++kw) {
                            const int tap = kh * 7 + kw;
                            const uint16_t* p = rptr + static_cast<int64_t>(w_idx[w + kw]) * C;
                            const float* wv = w_val_kc + static_cast<int64_t>(tap) * C + c0;
                            const float* wg = w_gate_kc + static_cast<int64_t>(tap) * C + c0;

                            __m512 u0 = bf16_to_f32_16(p);
                            __m512 u1 = bf16_to_f32_16(p + 16);
                            __m512 u2 = bf16_to_f32_16(p + 32);
                            __m512 u3 = bf16_to_f32_16(p + 48);

                            av0 = _mm512_fmadd_ps(u0, _mm512_loadu_ps(wv), av0);
                            ag0 = _mm512_fmadd_ps(u0, _mm512_loadu_ps(wg), ag0);
                            av1 = _mm512_fmadd_ps(u1, _mm512_loadu_ps(wv + 16), av1);
                            ag1 = _mm512_fmadd_ps(u1, _mm512_loadu_ps(wg + 16), ag1);
                            av2 = _mm512_fmadd_ps(u2, _mm512_loadu_ps(wv + 32), av2);
                            ag2 = _mm512_fmadd_ps(u2, _mm512_loadu_ps(wg + 32), ag2);
                            av3 = _mm512_fmadd_ps(u3, _mm512_loadu_ps(wv + 48), av3);
                            ag3 = _mm512_fmadd_ps(u3, _mm512_loadu_ps(wg + 48), ag3);
                        }
                    }

                    __m512 y0 = _mm512_mul_ps(_mm512_mul_ps(av0, fast_silu_16(ag0)), gm0);
                    __m512 y1 = _mm512_mul_ps(_mm512_mul_ps(av1, fast_silu_16(ag1)), gm1);
                    __m512 y2 = _mm512_mul_ps(_mm512_mul_ps(av2, fast_silu_16(ag2)), gm2);
                    __m512 y3 = _mm512_mul_ps(_mm512_mul_ps(av3, fast_silu_16(ag3)), gm3);

                    const int64_t off = (static_cast<int64_t>(h) * W + w) * C + c0;
                    if (add_residual) {
                        y0 = _mm512_add_ps(y0, bf16_to_f32_16(xb + off));
                        y1 = _mm512_add_ps(y1, bf16_to_f32_16(xb + off + 16));
                        y2 = _mm512_add_ps(y2, bf16_to_f32_16(xb + off + 32));
                        y3 = _mm512_add_ps(y3, bf16_to_f32_16(xb + off + 48));
                    }
                    f32_to_bf16_16(ob + off, y0);
                    f32_to_bf16_16(ob + off + 16, y1);
                    f32_to_bf16_16(ob + off + 32, y2);
                    f32_to_bf16_16(ob + off + 48, y3);
                }
            } else {
                // Tail channels (< 64)
                for (int w = 0; w < W; ++w) {
                    const int64_t off = (static_cast<int64_t>(h) * W + w) * C + c0;
                    for (int dc = 0; dc < c_rem; ++dc) {
                        int c = c0 + dc;
                        float av = b_val[c], ag = b_gate[c];
                        for (int kh = 0; kh < 7; ++kh) {
                            const uint16_t* rptr = row_ptrs[kh];
                            for (int kw = 0; kw < 7; ++kw) {
                                int tap = kh * 7 + kw;
                                float u = bf16_to_f32_scalar(rptr[static_cast<int64_t>(w_idx[w + kw]) * C + dc]);
                                av += u * w_val_kc[static_cast<int64_t>(tap) * C + c];
                                ag += u * w_gate_kc[static_cast<int64_t>(tap) * C + c];
                            }
                        }
                        float y = av * (ag / (1.0f + std::exp(-ag))) * gamma[c];
                        if (add_residual) y += bf16_to_f32_scalar(xb[off + dc]);
                        ob[off + dc] = f32_to_bf16_scalar(y);
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 9. Single 7x7 depthwise conv in NHWC (for QKVDepthwiseSpatial & SwiGLU.dw)
//    w_kc: pre-packed (49, C) float32, bias: (C,) float32 (may be null)
// ---------------------------------------------------------------------------
CK_EXPORT void dwconv7x7_nhwc_bf16(
    const uint16_t* x, uint16_t* out,
    const float* w_kc, const float* bias,
    int B, int H, int W, int C)
{
    const bool use_reflect = (H > 3 && W > 3);
    const int64_t img_stride = static_cast<int64_t>(H) * W * C;
    std::vector<int> h_idx(H + 6), w_idx(W + 6);
    for (int i = 0; i < H + 6; ++i) h_idx[i] = pad_idx(i - 3, H, use_reflect);
    for (int i = 0; i < W + 6; ++i) w_idx[i] = pad_idx(i - 3, W, use_reflect);

    const int c_tiles = (C + 63) / 64;
    const int total_tasks = B * H * c_tiles;

    #pragma omp parallel for schedule(static)
    for (int task = 0; task < total_tasks; ++task) {
        int b = task / (H * c_tiles);
        int rem = task % (H * c_tiles);
        int h = rem / c_tiles;
        int ct = rem % c_tiles;
        int c0 = ct * 64;
        int c_rem = std::min(64, C - c0);

        const uint16_t* xb = x + b * img_stride;
        uint16_t* ob = out + b * img_stride;

        const uint16_t* row_ptrs[7];
        for (int kh = 0; kh < 7; ++kh) {
            row_ptrs[kh] = xb + static_cast<int64_t>(h_idx[h + kh]) * W * C + c0;
        }

        if (c_rem == 64) {
            __m512 b0 = bias ? _mm512_loadu_ps(bias + c0)      : _mm512_setzero_ps();
            __m512 b1 = bias ? _mm512_loadu_ps(bias + c0 + 16) : _mm512_setzero_ps();
            __m512 b2 = bias ? _mm512_loadu_ps(bias + c0 + 32) : _mm512_setzero_ps();
            __m512 b3 = bias ? _mm512_loadu_ps(bias + c0 + 48) : _mm512_setzero_ps();

            for (int w = 0; w < W; ++w) {
                __m512 a0 = b0, a1 = b1, a2 = b2, a3 = b3;
                for (int kh = 0; kh < 7; ++kh) {
                    const uint16_t* rptr = row_ptrs[kh];
                    for (int kw = 0; kw < 7; ++kw) {
                        const int tap = kh * 7 + kw;
                        const uint16_t* p = rptr + static_cast<int64_t>(w_idx[w + kw]) * C;
                        const float* wt = w_kc + static_cast<int64_t>(tap) * C + c0;
                        a0 = _mm512_fmadd_ps(bf16_to_f32_16(p),      _mm512_loadu_ps(wt),      a0);
                        a1 = _mm512_fmadd_ps(bf16_to_f32_16(p + 16), _mm512_loadu_ps(wt + 16), a1);
                        a2 = _mm512_fmadd_ps(bf16_to_f32_16(p + 32), _mm512_loadu_ps(wt + 32), a2);
                        a3 = _mm512_fmadd_ps(bf16_to_f32_16(p + 48), _mm512_loadu_ps(wt + 48), a3);
                    }
                }
                const int64_t off = (static_cast<int64_t>(h) * W + w) * C + c0;
                f32_to_bf16_16(ob + off,      a0);
                f32_to_bf16_16(ob + off + 16, a1);
                f32_to_bf16_16(ob + off + 32, a2);
                f32_to_bf16_16(ob + off + 48, a3);
            }
        } else {
            for (int w = 0; w < W; ++w) {
                const int64_t off = (static_cast<int64_t>(h) * W + w) * C + c0;
                for (int dc = 0; dc < c_rem; ++dc) {
                    int c = c0 + dc;
                    float acc = bias ? bias[c] : 0.0f;
                    for (int kh = 0; kh < 7; ++kh) {
                        const uint16_t* rptr = row_ptrs[kh];
                        for (int kw = 0; kw < 7; ++kw) {
                            int tap = kh * 7 + kw;
                            acc += bf16_to_f32_scalar(rptr[static_cast<int64_t>(w_idx[w + kw]) * C + dc])
                                 * w_kc[static_cast<int64_t>(tap) * C + c];
                        }
                    }
                    ob[off + dc] = f32_to_bf16_scalar(acc);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 10. Fused QKV split + Q/K RMSNorm + Q/K RoPE (interleaved pairs)
//     qkv: (BT, N, 3 * H * D) BF16
//     q_out, k_out, v_out: (BT, H, N, D) BF16
//     q_norm_w, k_norm_w: (D,) float32 (may be null to skip norm)
//     cos_tbl, sin_tbl: (N, D/2) float32 (may be null to skip RoPE)
// ---------------------------------------------------------------------------
CK_EXPORT void qkv_split_norm_rope_bf16(
    const uint16_t* qkv,
    uint16_t* q_out, uint16_t* k_out, uint16_t* v_out,
    const float* q_norm_w, const float* k_norm_w, float norm_eps,
    const float* cos_tbl, const float* sin_tbl,
    int BT, int N, int H, int D)
{
    const int HD = H * D;
    const int C3 = 3 * HD;
    const int D2 = D / 2;
    const float inv_d = 1.0f / static_cast<float>(D);
    const int64_t total_jobs = static_cast<int64_t>(BT) * N;

    #pragma omp parallel for schedule(static)
    for (int64_t job = 0; job < total_jobs; ++job) {
        int bt = static_cast<int>(job / N);
        int n  = static_cast<int>(job % N);
        const uint16_t* src = qkv + job * C3;
        const float* c_row = cos_tbl ? (cos_tbl + static_cast<int64_t>(n) * D2) : nullptr;
        const float* s_row = sin_tbl ? (sin_tbl + static_cast<int64_t>(n) * D2) : nullptr;

        for (int h = 0; h < H; ++h) {
            const int64_t dst_off = (static_cast<int64_t>(bt) * H + h) * N * D + static_cast<int64_t>(n) * D;
            const uint16_t* q_in = src + h * D;
            const uint16_t* k_in = src + HD + h * D;
            const uint16_t* v_in = src + 2 * HD + h * D;

            // V: straight copy
            std::memcpy(v_out + dst_off, v_in, static_cast<size_t>(D) * 2);

            // Q: optional RMSNorm + optional RoPE
            alignas(64) float buf[128];
            float sum_q = 0.0f;
            for (int d = 0; d < D; ++d) {
                float v = bf16_to_f32_scalar(q_in[d]);
                buf[d] = v;
                sum_q += v * v;
            }
            if (q_norm_w) {
                float inv_rms = 1.0f / std::sqrt(sum_q * inv_d + norm_eps);
                for (int d = 0; d < D; ++d) buf[d] *= inv_rms * q_norm_w[d];
            }
            uint16_t* qd = q_out + dst_off;
            if (c_row) {
                for (int p = 0; p < D2; ++p) {
                    float x1 = buf[2 * p], x2 = buf[2 * p + 1];
                    float cv = c_row[p], sv = s_row[p];
                    qd[2 * p]     = f32_to_bf16_scalar(x1 * cv - x2 * sv);
                    qd[2 * p + 1] = f32_to_bf16_scalar(x1 * sv + x2 * cv);
                }
            } else {
                for (int d = 0; d < D; ++d) qd[d] = f32_to_bf16_scalar(buf[d]);
            }

            // K: optional RMSNorm + optional RoPE
            float sum_k = 0.0f;
            for (int d = 0; d < D; ++d) {
                float v = bf16_to_f32_scalar(k_in[d]);
                buf[d] = v;
                sum_k += v * v;
            }
            if (k_norm_w) {
                float inv_rms = 1.0f / std::sqrt(sum_k * inv_d + norm_eps);
                for (int d = 0; d < D; ++d) buf[d] *= inv_rms * k_norm_w[d];
            }
            uint16_t* kd = k_out + dst_off;
            if (c_row) {
                for (int p = 0; p < D2; ++p) {
                    float x1 = buf[2 * p], x2 = buf[2 * p + 1];
                    float cv = c_row[p], sv = s_row[p];
                    kd[2 * p]     = f32_to_bf16_scalar(x1 * cv - x2 * sv);
                    kd[2 * p + 1] = f32_to_bf16_scalar(x1 * sv + x2 * cv);
                }
            } else {
                for (int d = 0; d < D; ++d) kd[d] = f32_to_bf16_scalar(buf[d]);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 11. In-place interleaved RoPE on (BH, N, D) BF16 with (N, D/2) FP32 cos/sin
// ---------------------------------------------------------------------------
CK_EXPORT void rope_inplace_bf16(
    uint16_t* x, const float* cos_tbl, const float* sin_tbl,
    int BH, int N, int D)
{
    const int D2 = D / 2;
    #pragma omp parallel for schedule(static)
    for (int bh = 0; bh < BH; ++bh) {
        uint16_t* base = x + static_cast<int64_t>(bh) * N * D;
        for (int n = 0; n < N; ++n) {
            uint16_t* row = base + static_cast<int64_t>(n) * D;
            const float* c_row = cos_tbl + static_cast<int64_t>(n) * D2;
            const float* s_row = sin_tbl + static_cast<int64_t>(n) * D2;
            for (int p = 0; p < D2; ++p) {
                float x1 = bf16_to_f32_scalar(row[2 * p]);
                float x2 = bf16_to_f32_scalar(row[2 * p + 1]);
                float cv = c_row[p], sv = s_row[p];
                row[2 * p]     = f32_to_bf16_scalar(x1 * cv - x2 * sv);
                row[2 * p + 1] = f32_to_bf16_scalar(x1 * sv + x2 * cv);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 13. FP32 -> BF16 copy/pad & BF16 -> FP32 copy/unpad+bias (for FP32 foundations)
// ---------------------------------------------------------------------------
CK_EXPORT void copy_pad_f32_to_bf16(
    const float* src, uint16_t* dst,
    int M, int K, int M_pad, int K_pad)
{
    #pragma omp parallel for schedule(static)
    for (int m = 0; m < M_pad; ++m) {
        uint16_t* drow = dst + static_cast<int64_t>(m) * K_pad;
        if (m >= M) {
            std::memset(drow, 0, static_cast<size_t>(K_pad) * 2);
            continue;
        }
        const float* srow = src + static_cast<int64_t>(m) * K;
        int k = 0;
        for (; k + 16 <= K; k += 16) {
            f32_to_bf16_16(drow + k, _mm512_loadu_ps(srow + k));
        }
        for (; k < K; ++k) {
            drow[k] = f32_to_bf16_scalar(srow[k]);
        }
        if (K_pad > K) {
            std::memset(drow + K, 0, static_cast<size_t>(K_pad - K) * 2);
        }
    }
}

CK_EXPORT void copy_unpad_bias_bf16_to_f32(
    const uint16_t* src, float* dst, const float* bias,
    int M, int N, int N_pad)
{
    #pragma omp parallel for schedule(static)
    for (int m = 0; m < M; ++m) {
        const uint16_t* srow = src + static_cast<int64_t>(m) * N_pad;
        float* drow = dst + static_cast<int64_t>(m) * N;
        int n = 0;
        if (bias) {
            for (; n + 16 <= N; n += 16) {
                __m512 v = _mm512_add_ps(bf16_to_f32_16(srow + n), _mm512_loadu_ps(bias + n));
                _mm512_storeu_ps(drow + n, v);
            }
            for (; n < N; ++n) {
                drow[n] = bf16_to_f32_scalar(srow[n]) + bias[n];
            }
        } else {
            for (; n + 16 <= N; n += 16) {
                _mm512_storeu_ps(drow + n, bf16_to_f32_16(srow + n));
            }
            for (; n < N; ++n) {
                drow[n] = bf16_to_f32_scalar(srow[n]);
            }
        }
    }
}

CK_EXPORT void pack_q_attn_v4_f32(
    const float* q_f32, uint8_t* dst,
    int H_grp, int Q, int D, int D_pad, int bq, float scale,
    int q_start, int q_len)
{
    const int ROWS = 4;
    const int waves = (q_len + ROWS * bq - 1) / (ROWS * bq);
    const int Q16 = bq / 16;
    const int D8 = D_pad / 8;
    const int64_t q_tile_bytes = static_cast<int64_t>(bq) * D_pad * 9 / 8;
    const int64_t total_jobs = static_cast<int64_t>(8) * waves * ROWS;
    const __m256 vscale = _mm256_set1_ps(scale);

    #pragma omp parallel for schedule(static)
    for (int64_t job = 0; job < total_jobs; ++job) {
        int col = static_cast<int>(job / (waves * ROWS));
        int rem = static_cast<int>(job % (waves * ROWS));
        int wv = rem / ROWS;
        int rw = rem % ROWS;
        uint8_t* out = dst + job * q_tile_bytes;

        if (col >= H_grp) {
            std::memset(out, 0, q_tile_bytes);
            continue;
        }
        const float* q_head = q_f32 + static_cast<int64_t>(col) * Q * D;
        const int q_tile_base = q_start + (wv * ROWS + rw) * bq;

        for (int qp = 0; qp < Q16; ++qp) {
            for (int d8 = 0; d8 < D8; ++d8) {
                int d_base = d8 * 8;
                for (int pair = 0; pair < 2; ++pair) {
                    int q_blk_base = q_tile_base + (qp * 2 + pair) * 8;
                    for (int qi = 0; qi < 8; ++qi) {
                        int q_idx = q_blk_base + qi;
                        if (q_idx >= q_start + q_len || q_idx >= Q || d_base >= D) {
                            std::memset(out, 0, 9);
                        } else if (d_base + 8 <= D) {
                            __m256 v = _mm256_mul_ps(_mm256_loadu_ps(q_head + static_cast<int64_t>(q_idx) * D + d_base), vscale);
                            encode_bfp16ebs8_8f(v, out);
                        } else {
                            alignas(32) float tmp[8] = {0};
                            int valid = D - d_base;
                            for (int di = 0; di < valid; ++di) {
                                tmp[di] = q_head[static_cast<int64_t>(q_idx) * D + d_base + di] * scale;
                            }
                            encode_bfp16ebs8_8f(_mm256_load_ps(tmp), out);
                        }
                        out += 9;
                    }
                }
            }
        }
    }
}

CK_EXPORT void pack_kv_attn_v4_f32(
    const float* k_f32, const float* v_f32, uint8_t* dst,
    int H_grp, int K, int D, int D_pad)
{
    const int BK = 64;
    const int K8 = 8;
    const int K16 = 4;
    const int D8 = D_pad / 8;
    const int D16 = D8 / 2;
    const int k_blocks = (K + BK - 1) / BK;
    const int64_t half_bytes = static_cast<int64_t>(BK) * D_pad * 9 / 8;
    const int64_t kv_tile_bytes = 2 * half_bytes;
    const int64_t total_jobs = static_cast<int64_t>(8) * k_blocks;

    #pragma omp parallel for schedule(static)
    for (int64_t job = 0; job < total_jobs; ++job) {
        int col = static_cast<int>(job / k_blocks);
        int kb = static_cast<int>(job % k_blocks);
        uint8_t* out = dst + job * kv_tile_bytes;

        if (col >= H_grp) {
            std::memset(out, 0, kv_tile_bytes);
            continue;
        }
        const float* k_head = k_f32 + static_cast<int64_t>(col) * K * D;
        const float* v_head = v_f32 + static_cast<int64_t>(col) * K * D;
        const int k_tile_base = kb * BK;

        uint8_t* out_k = out;
        for (int kp = 0; kp < K16; ++kp) {
            for (int d8 = 0; d8 < D8; ++d8) {
                int d_base = d8 * 8;
                for (int pair = 0; pair < 2; ++pair) {
                    int k_blk_base = k_tile_base + (kp * 2 + pair) * 8;
                    for (int ki = 0; ki < 8; ++ki) {
                        int k_idx = k_blk_base + ki;
                        if (k_idx >= K || d_base >= D) {
                            std::memset(out_k, 0, 9);
                        } else if (d_base + 8 <= D) {
                            encode_bfp16ebs8_8f(_mm256_loadu_ps(k_head + static_cast<int64_t>(k_idx) * D + d_base), out_k);
                        } else {
                            alignas(32) float tmp[8] = {0};
                            int valid = D - d_base;
                            for (int di = 0; di < valid; ++di) {
                                tmp[di] = k_head[static_cast<int64_t>(k_idx) * D + d_base + di];
                            }
                            encode_bfp16ebs8_8f(_mm256_load_ps(tmp), out_k);
                        }
                        out_k += 9;
                    }
                }
            }
        }

        uint8_t* out_v = out + half_bytes;
        for (int dp = 0; dp < D16; ++dp) {
            for (int k8 = 0; k8 < K8; ++k8) {
                int k_blk_base = k_tile_base + k8 * 8;
                for (int pair = 0; pair < 2; ++pair) {
                    int d_base = (dp * 2 + pair) * 8;
                    __m256 rows[8];
                    if (k_blk_base + 8 <= K && d_base + 8 <= D) {
                        for (int ki = 0; ki < 8; ++ki) {
                            rows[ki] = _mm256_loadu_ps(v_head + static_cast<int64_t>(k_blk_base + ki) * D + d_base);
                        }
                    } else {
                        for (int ki = 0; ki < 8; ++ki) {
                            int k_idx = k_blk_base + ki;
                            if (k_idx >= K || d_base >= D) {
                                rows[ki] = _mm256_setzero_ps();
                            } else if (d_base + 8 <= D) {
                                rows[ki] = _mm256_loadu_ps(v_head + static_cast<int64_t>(k_idx) * D + d_base);
                            } else {
                                alignas(32) float tmp[8] = {0};
                                int valid = D - d_base;
                                for (int di = 0; di < valid; ++di) {
                                    tmp[di] = v_head[static_cast<int64_t>(k_idx) * D + d_base + di];
                                }
                                rows[ki] = _mm256_load_ps(tmp);
                            }
                        }
                    }
                    transpose_8x8_ps(rows[0], rows[1], rows[2], rows[3], rows[4], rows[5], rows[6], rows[7]);
                    for (int di = 0; di < 8; ++di) {
                        encode_bfp16ebs8_8f(rows[di], out_v);
                        out_v += 9;
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 14. im2col for Conv2d (PatchifyConv / Downsample4 / Upsample smooth):
//     src_nchw: (B, C, H, W) BF16 -> dst: (M_pad, K_pad) BF16
//     Extracts output rows [m_start, m_start + m_count) into dst[0..M_pad).
// ---------------------------------------------------------------------------
CK_EXPORT void im2col_bf16_pad(
    const uint16_t* src_nchw, uint16_t* dst,
    int B, int C, int H, int W,
    int k, int stride, int pad,
    int m_start, int m_count, int M_pad, int K_pad)
{
    const int H_out = (H + 2 * pad - k) / stride + 1;
    const int W_out = (W + 2 * pad - k) / stride + 1;
    const int64_t HW_out = static_cast<int64_t>(H_out) * W_out;
    const int64_t HW = static_cast<int64_t>(H) * W;
    const int64_t CHW = static_cast<int64_t>(C) * HW;
    const int kk = k * k;
    const int K = C * kk;

    #pragma omp parallel for schedule(static)
    for (int m_local = 0; m_local < M_pad; ++m_local) {
        uint16_t* drow = dst + static_cast<int64_t>(m_local) * K_pad;
        if (m_local >= m_count) {
            std::memset(drow, 0, static_cast<size_t>(K_pad) * 2);
            continue;
        }
        int64_t m = static_cast<int64_t>(m_start) + m_local;
        int b = static_cast<int>(m / HW_out);
        int rem = static_cast<int>(m % HW_out);
        int ho = rem / W_out;
        int wo = rem % W_out;
        int hi0 = ho * stride - pad;
        int wi0 = wo * stride - pad;
        const uint16_t* sb = src_nchw + b * CHW;

        if (hi0 >= 0 && hi0 + k <= H && wi0 >= 0 && wi0 + k <= W) {
            // Fast interior path: AVX-512 vector copy for k=32 (64B), memcpy otherwise
            if (k == 32) {
                for (int c = 0; c < C; ++c) {
                    const uint16_t* sc = sb + c * HW + static_cast<int64_t>(hi0) * W + wi0;
                    uint16_t* dc = drow + c * 1024;
                    for (int kh = 0; kh < 32; ++kh) {
                        __m512i v = _mm512_loadu_si512(reinterpret_cast<const void*>(sc + static_cast<int64_t>(kh) * W));
                        _mm512_storeu_si512(reinterpret_cast<void*>(dc + kh * 32), v);
                    }
                }
            } else {
                for (int c = 0; c < C; ++c) {
                    const uint16_t* sc = sb + c * HW;
                    uint16_t* dc = drow + c * kk;
                    for (int kh = 0; kh < k; ++kh) {
                        std::memcpy(dc + kh * k, sc + static_cast<int64_t>(hi0 + kh) * W + wi0, static_cast<size_t>(k) * 2);
                    }
                }
            }
        } else {
            // Border path: zero-pad out-of-bounds pixels
            for (int c = 0; c < C; ++c) {
                const uint16_t* sc = sb + c * HW;
                uint16_t* dc = drow + c * kk;
                for (int kh = 0; kh < k; ++kh) {
                    int hi = hi0 + kh;
                    uint16_t* dkr = dc + kh * k;
                    if (hi < 0 || hi >= H) {
                        std::memset(dkr, 0, static_cast<size_t>(k) * 2);
                    } else {
                        const uint16_t* sr = sc + static_cast<int64_t>(hi) * W;
                        int kw_lo = std::max(0, -wi0);
                        int kw_hi = std::min(k, W - wi0);
                        if (kw_lo > 0) std::memset(dkr, 0, static_cast<size_t>(kw_lo) * 2);
                        if (kw_hi > kw_lo) {
                            std::memcpy(dkr + kw_lo, sr + (wi0 + kw_lo), static_cast<size_t>(kw_hi - kw_lo) * 2);
                        }
                        if (kw_hi < k) std::memset(dkr + kw_hi, 0, static_cast<size_t>(k - kw_hi) * 2);
                    }
                }
            }
        }
        if (K_pad > K) {
            std::memset(drow + K, 0, static_cast<size_t>(K_pad - K) * 2);
        }
    }
}

// ---------------------------------------------------------------------------
// 15. Fused Swin 2D/3D QKV pad + window_partition + split + Q/K RMSNorm + RoPE -> FP32!
//     qkv_nthwc: (B, T, H, W, 3*num_heads*head_dim) BF16
//     q_out, k_out, v_out: (B * nH * nW, num_heads, T * w * w, head_dim) FP32
// ---------------------------------------------------------------------------
CK_EXPORT void swin3d_qkv_window_norm_rope_f32(
    const uint16_t* qkv_nthwc,
    float* q_out, float* k_out, float* v_out,
    const float* q_norm_w, const float* k_norm_w, float norm_eps,
    const float* cos_tbl, const float* sin_tbl,
    int B, int T, int H, int W, int Hp, int Wp, int win,
    int num_heads, int head_dim)
{
    const int nH = Hp / win;
    const int nW = Wp / win;
    const int N_tok = T * win * win;
    const int HD = num_heads * head_dim;
    const int C3 = 3 * HD;
    const int D2 = head_dim / 2;
    const float inv_d = 1.0f / static_cast<float>(head_dim);
    const int nW_total = B * nH * nW;

    #pragma omp parallel for schedule(static)
    for (int win_idx = 0; win_idx < nW_total; ++win_idx) {
        int b = win_idx / (nH * nW);
        int rem = win_idx % (nH * nW);
        int ih = rem / nW;
        int iw = rem % nW;
        int h0 = ih * win;
        int w0 = iw * win;

        float* q_win = q_out + static_cast<int64_t>(win_idx) * num_heads * N_tok * head_dim;
        float* k_win = k_out + static_cast<int64_t>(win_idx) * num_heads * N_tok * head_dim;
        float* v_win = v_out + static_cast<int64_t>(win_idx) * num_heads * N_tok * head_dim;

        for (int t = 0; t < T; ++t) {
            const uint16_t* src_bt = qkv_nthwc + (static_cast<int64_t>(b) * T + t) * H * W * C3;
            for (int dh = 0; dh < win; ++dh) {
                int hy = h0 + dh;
                for (int dw = 0; dw < win; ++dw) {
                    int wx = w0 + dw;
                    int tok = (t * win + dh) * win + dw;
                    if (hy >= H || wx >= W) {
                        for (int h = 0; h < num_heads; ++h) {
                            int64_t off = (static_cast<int64_t>(h) * N_tok + tok) * head_dim;
                            std::memset(q_win + off, 0, static_cast<size_t>(head_dim) * 4);
                            std::memset(k_win + off, 0, static_cast<size_t>(head_dim) * 4);
                            std::memset(v_win + off, 0, static_cast<size_t>(head_dim) * 4);
                        }
                        continue;
                    }
                    const uint16_t* src = src_bt + (static_cast<int64_t>(hy) * W + wx) * C3;
                    const float* c_row = cos_tbl ? (cos_tbl + static_cast<int64_t>(tok) * D2) : nullptr;
                    const float* s_row = sin_tbl ? (sin_tbl + static_cast<int64_t>(tok) * D2) : nullptr;

                    for (int h = 0; h < num_heads; ++h) {
                        int64_t off = (static_cast<int64_t>(h) * N_tok + tok) * head_dim;
                        const uint16_t* q_in = src + h * head_dim;
                        const uint16_t* k_in = src + HD + h * head_dim;
                        const uint16_t* v_in = src + 2 * HD + h * head_dim;

                        // V: BF16 -> FP32
                        float* vd = v_win + off;
                        int d = 0;
                        for (; d + 16 <= head_dim; d += 16) {
                            _mm512_storeu_ps(vd + d, bf16_to_f32_16(v_in + d));
                        }
                        for (; d < head_dim; ++d) vd[d] = bf16_to_f32_scalar(v_in[d]);

                        // Q: BF16 -> FP32 + RMSNorm + RoPE
                        alignas(64) float buf[128];
                        __m512 sum_v = _mm512_setzero_ps();
                        d = 0;
                        for (; d + 16 <= head_dim; d += 16) {
                            __m512 v = bf16_to_f32_16(q_in + d);
                            _mm512_store_ps(buf + d, v);
                            sum_v = _mm512_fmadd_ps(v, v, sum_v);
                        }
                        float sum_q = _mm512_reduce_add_ps(sum_v);
                        for (; d < head_dim; ++d) {
                            float v = bf16_to_f32_scalar(q_in[d]);
                            buf[d] = v;
                            sum_q += v * v;
                        }
                        if (q_norm_w) {
                            __m512 ir = _mm512_set1_ps(1.0f / std::sqrt(sum_q * inv_d + norm_eps));
                            d = 0;
                            for (; d + 16 <= head_dim; d += 16) {
                                __m512 v = _mm512_load_ps(buf + d);
                                _mm512_store_ps(buf + d, _mm512_mul_ps(_mm512_mul_ps(v, ir), _mm512_loadu_ps(q_norm_w + d)));
                            }
                            float inv_r = 1.0f / std::sqrt(sum_q * inv_d + norm_eps);
                            for (; d < head_dim; ++d) buf[d] *= inv_r * q_norm_w[d];
                        }
                        float* qd = q_win + off;
                        if (c_row) {
                            for (int p = 0; p < D2; ++p) {
                                float x1 = buf[2 * p], x2 = buf[2 * p + 1];
                                float cv = c_row[p], sv = s_row[p];
                                qd[2 * p]     = x1 * cv - x2 * sv;
                                qd[2 * p + 1] = x1 * sv + x2 * cv;
                            }
                        } else {
                            std::memcpy(qd, buf, static_cast<size_t>(head_dim) * 4);
                        }

                        // K: BF16 -> FP32 + RMSNorm + RoPE
                        sum_v = _mm512_setzero_ps();
                        d = 0;
                        for (; d + 16 <= head_dim; d += 16) {
                            __m512 v = bf16_to_f32_16(k_in + d);
                            _mm512_store_ps(buf + d, v);
                            sum_v = _mm512_fmadd_ps(v, v, sum_v);
                        }
                        float sum_k = _mm512_reduce_add_ps(sum_v);
                        for (; d < head_dim; ++d) {
                            float v = bf16_to_f32_scalar(k_in[d]);
                            buf[d] = v;
                            sum_k += v * v;
                        }
                        if (k_norm_w) {
                            __m512 ir = _mm512_set1_ps(1.0f / std::sqrt(sum_k * inv_d + norm_eps));
                            d = 0;
                            for (; d + 16 <= head_dim; d += 16) {
                                __m512 v = _mm512_load_ps(buf + d);
                                _mm512_store_ps(buf + d, _mm512_mul_ps(_mm512_mul_ps(v, ir), _mm512_loadu_ps(k_norm_w + d)));
                            }
                            float inv_r = 1.0f / std::sqrt(sum_k * inv_d + norm_eps);
                            for (; d < head_dim; ++d) buf[d] *= inv_r * k_norm_w[d];
                        }
                        float* kd = k_win + off;
                        if (c_row) {
                            for (int p = 0; p < D2; ++p) {
                                float x1 = buf[2 * p], x2 = buf[2 * p + 1];
                                float cv = c_row[p], sv = s_row[p];
                                kd[2 * p]     = x1 * cv - x2 * sv;
                                kd[2 * p + 1] = x1 * sv + x2 * cv;
                            }
                        } else {
                            std::memcpy(kd, buf, static_cast<size_t>(head_dim) * 4);
                        }
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 16. Fused Swin 2D/3D headwise gate + transpose + window_unpartition + crop -> BF16
//     attn_f32: (B * nH * nW, num_heads, T * win * win, head_dim) FP32
//     gate_sig_f32: (B, T, H, W, num_heads) FP32 (sigmoid already applied)
//     out_nthwc: (B, T, H, W, num_heads * head_dim) BF16
// ---------------------------------------------------------------------------
CK_EXPORT void swin3d_gate_unpartition_bf16(
    const float* attn_f32, const float* gate_sig_f32, uint16_t* out_nthwc,
    int B, int T, int H, int W, int Hp, int Wp, int win,
    int num_heads, int head_dim)
{
    const int nH = Hp / win;
    const int nW = Wp / win;
    const int N_tok = T * win * win;
    const int C = num_heads * head_dim;
    const int total_rows = B * T * H;

    #pragma omp parallel for schedule(static)
    for (int row = 0; row < total_rows; ++row) {
        int b = row / (T * H);
        int rem = row % (T * H);
        int t = rem / H;
        int hy = rem % H;
        int ih = hy / win;
        int dh = hy % win;

        uint16_t* dst_row = out_nthwc + static_cast<int64_t>(row) * W * C;
        const float* gate_row = gate_sig_f32 + static_cast<int64_t>(row) * W * num_heads;

        for (int wx = 0; wx < W; ++wx) {
            int iw = wx / win;
            int dw = wx % win;
            int win_idx = (b * nH + ih) * nW + iw;
            int tok = (t * win + dh) * win + dw;
            const float* a_win = attn_f32 + static_cast<int64_t>(win_idx) * num_heads * N_tok * head_dim;
            const float* g_pix = gate_row + wx * num_heads;
            uint16_t* d_pix = dst_row + static_cast<int64_t>(wx) * C;

            for (int h = 0; h < num_heads; ++h) {
                const float* src_h = a_win + (static_cast<int64_t>(h) * N_tok + tok) * head_dim;
                uint16_t* dst_h = d_pix + h * head_dim;
                __m512 vg = _mm512_set1_ps(g_pix[h]);
                int d = 0;
                for (; d + 16 <= head_dim; d += 16) {
                    f32_to_bf16_16(dst_h + d, _mm512_mul_ps(_mm512_loadu_ps(src_h + d), vg));
                }
                for (; d < head_dim; ++d) {
                    dst_h[d] = f32_to_bf16_scalar(src_h[d] * g_pix[h]);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 17. Fast OpenMP row gather/scatter for shifted Swin region_groups
// ---------------------------------------------------------------------------
CK_EXPORT void gather_rows_f32(
    const float* src, float* dst, const int64_t* idx,
    int n_idx, int64_t row_elems)
{
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n_idx; ++i) {
        std::memcpy(dst + static_cast<int64_t>(i) * row_elems,
                    src + idx[i] * row_elems,
                    static_cast<size_t>(row_elems) * 4);
    }
}

CK_EXPORT void scatter_rows_f32(
    const float* src, float* dst, const int64_t* idx,
    int n_idx, int64_t row_elems)
{
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n_idx; ++i) {
        std::memcpy(dst + idx[i] * row_elems,
                    src + static_cast<int64_t>(i) * row_elems,
                    static_cast<size_t>(row_elems) * 4);
    }
}

// ---------------------------------------------------------------------------
// 18. Fast OpenMP 2D window+token gather/scatter for shifted Swin edge groups
//     src: (nW_total, H, N_tok, D) FP32
//     dst: (n_win, H, n_tok, D) FP32
// ---------------------------------------------------------------------------
CK_EXPORT void gather_win_tok_f32(
    const float* src, float* dst,
    const int64_t* win_idx, int n_win,
    const int64_t* tok_idx, int n_tok,
    int H, int N_tok, int D)
{
    const int total = n_win * H;
    #pragma omp parallel for schedule(static)
    for (int wh = 0; wh < total; ++wh) {
        int wi = wh / H;
        int h  = wh % H;
        int64_t w_src = win_idx[wi];
        const float* s_base = src + (w_src * H + h) * N_tok * D;
        float* d_base = dst + static_cast<int64_t>(wh) * n_tok * D;
        for (int ti = 0; ti < n_tok; ++ti) {
            std::memcpy(d_base + static_cast<int64_t>(ti) * D,
                        s_base + tok_idx[ti] * D,
                        static_cast<size_t>(D) * 4);
        }
    }
}

CK_EXPORT void scatter_win_tok_f32(
    const float* src, float* dst,
    const int64_t* win_idx, int n_win,
    const int64_t* tok_idx, int n_tok,
    int H, int N_tok, int D)
{
    const int total = n_win * H;
    #pragma omp parallel for schedule(static)
    for (int wh = 0; wh < total; ++wh) {
        int wi = wh / H;
        int h  = wh % H;
        int64_t w_dst = win_idx[wi];
        const float* s_base = src + static_cast<int64_t>(wh) * n_tok * D;
        float* d_base = dst + (w_dst * H + h) * N_tok * D;
        for (int ti = 0; ti < n_tok; ++ti) {
            std::memcpy(d_base + tok_idx[ti] * D,
                        s_base + static_cast<int64_t>(ti) * D,
                        static_cast<size_t>(D) * 4);
        }
    }
}

// ---------------------------------------------------------------------------
// 19. Fast OpenMP copy of FlashAttention output (COLS, q_pad, D_pad) BF16
//     -> out[h0:h0+hc, q0:q0+qc, :D] BF16 or FP32
// ---------------------------------------------------------------------------
CK_EXPORT void copy_attn_out_bf16(
    const uint16_t* src_o, uint16_t* dst_out,
    int hc, int qc, int Nq, int q0, int q_pad, int D, int D_pad)
{
    const int total = hc * qc;
    #pragma omp parallel for schedule(static)
    for (int idx = 0; idx < total; ++idx) {
        int h = idx / qc;
        int q = idx % qc;
        const uint16_t* s = src_o + (static_cast<int64_t>(h) * q_pad + q) * D_pad;
        uint16_t* d = dst_out + (static_cast<int64_t>(h) * Nq + (q0 + q)) * D;
        std::memcpy(d, s, static_cast<size_t>(D) * 2);
    }
}

CK_EXPORT void copy_attn_out_f32(
    const uint16_t* src_o, float* dst_out,
    int hc, int qc, int Nq, int q0, int q_pad, int D, int D_pad)
{
    const int total = hc * qc;
    #pragma omp parallel for schedule(static)
    for (int idx = 0; idx < total; ++idx) {
        int h = idx / qc;
        int q = idx % qc;
        const uint16_t* s = src_o + (static_cast<int64_t>(h) * q_pad + q) * D_pad;
        float* d = dst_out + (static_cast<int64_t>(h) * Nq + (q0 + q)) * D;
        int di = 0;
        for (; di + 16 <= D; di += 16) {
            _mm512_storeu_ps(d + di, bf16_to_f32_16(s + di));
        }
        for (; di < D; ++di) d[di] = bf16_to_f32_scalar(s[di]);
    }
}

// ---------------------------------------------------------------------------
// 20. im2col slice along K (c_start..c_start+c_count) for large-K Conv2d (Downsample4)
// ---------------------------------------------------------------------------
CK_EXPORT void im2col_cslice_bf16_pad(
    const uint16_t* src_nchw, uint16_t* dst,
    int B, int C_total, int c_start, int c_count, int H, int W,
    int k, int stride, int pad,
    int m_start, int m_count, int M_pad, int K_pad)
{
    const int H_out = (H + 2 * pad - k) / stride + 1;
    const int W_out = (W + 2 * pad - k) / stride + 1;
    const int64_t HW_out = static_cast<int64_t>(H_out) * W_out;
    const int64_t HW = static_cast<int64_t>(H) * W;
    const int64_t CHW = static_cast<int64_t>(C_total) * HW;
    const int kk = k * k;
    const int K = c_count * kk;

    #pragma omp parallel for schedule(static)
    for (int m_local = 0; m_local < M_pad; ++m_local) {
        uint16_t* drow = dst + static_cast<int64_t>(m_local) * K_pad;
        if (m_local >= m_count) {
            std::memset(drow, 0, static_cast<size_t>(K_pad) * 2);
            continue;
        }
        int64_t m = static_cast<int64_t>(m_start) + m_local;
        int b = static_cast<int>(m / HW_out);
        int rem = static_cast<int>(m % HW_out);
        int ho = rem / W_out;
        int wo = rem % W_out;
        int hi0 = ho * stride - pad;
        int wi0 = wo * stride - pad;
        const uint16_t* sb = src_nchw + b * CHW + static_cast<int64_t>(c_start) * HW;

        if (hi0 >= 0 && hi0 + k <= H && wi0 >= 0 && wi0 + k <= W) {
            for (int c = 0; c < c_count; ++c) {
                const uint16_t* sc = sb + c * HW;
                uint16_t* dc = drow + c * kk;
                for (int kh = 0; kh < k; ++kh) {
                    std::memcpy(dc + kh * k, sc + static_cast<int64_t>(hi0 + kh) * W + wi0, static_cast<size_t>(k) * 2);
                }
            }
        } else {
            for (int c = 0; c < c_count; ++c) {
                const uint16_t* sc = sb + c * HW;
                uint16_t* dc = drow + c * kk;
                for (int kh = 0; kh < k; ++kh) {
                    int hi = hi0 + kh;
                    uint16_t* dkr = dc + kh * k;
                    if (hi < 0 || hi >= H) {
                        std::memset(dkr, 0, static_cast<size_t>(k) * 2);
                    } else {
                        const uint16_t* sr = sc + static_cast<int64_t>(hi) * W;
                        int kw_lo = std::max(0, -wi0);
                        int kw_hi = std::min(k, W - wi0);
                        if (kw_lo > 0) std::memset(dkr, 0, static_cast<size_t>(kw_lo) * 2);
                        if (kw_hi > kw_lo) {
                            std::memcpy(dkr + kw_lo, sr + (wi0 + kw_lo), static_cast<size_t>(kw_hi - kw_lo) * 2);
                        }
                        if (kw_hi < k) std::memset(dkr + kw_hi, 0, static_cast<size_t>(k - kw_hi) * 2);
                    }
                }
            }
        }
        if (K_pad > K) {
            std::memset(drow + K, 0, static_cast<size_t>(K_pad - K) * 2);
        }
    }
}

CK_EXPORT void accum_unpad_bf16_to_f32(
    const uint16_t* src, float* accum,
    int M, int N, int N_pad, int zero_init)
{
    #pragma omp parallel for schedule(static)
    for (int m = 0; m < M; ++m) {
        const uint16_t* srow = src + static_cast<int64_t>(m) * N_pad;
        float* drow = accum + static_cast<int64_t>(m) * N;
        int n = 0;
        if (zero_init) {
            for (; n + 16 <= N; n += 16) _mm512_storeu_ps(drow + n, bf16_to_f32_16(srow + n));
            for (; n < N; ++n) drow[n] = bf16_to_f32_scalar(srow[n]);
        } else {
            for (; n + 16 <= N; n += 16) {
                _mm512_storeu_ps(drow + n, _mm512_add_ps(_mm512_loadu_ps(drow + n), bf16_to_f32_16(srow + n)));
            }
            for (; n < N; ++n) drow[n] += bf16_to_f32_scalar(srow[n]);
        }
    }
}

CK_EXPORT void f32_add_bias_to_bf16(
    const float* src, uint16_t* dst, const float* bias, int M, int N)
{
    #pragma omp parallel for schedule(static)
    for (int m = 0; m < M; ++m) {
        const float* srow = src + static_cast<int64_t>(m) * N;
        uint16_t* drow = dst + static_cast<int64_t>(m) * N;
        int n = 0;
        if (bias) {
            for (; n + 16 <= N; n += 16) {
                f32_to_bf16_16(drow + n, _mm512_add_ps(_mm512_loadu_ps(srow + n), _mm512_loadu_ps(bias + n)));
            }
            for (; n < N; ++n) drow[n] = f32_to_bf16_scalar(srow[n] + bias[n]);
        } else {
            for (; n + 16 <= N; n += 16) f32_to_bf16_16(drow + n, _mm512_loadu_ps(srow + n));
            for (; n < N; ++n) drow[n] = f32_to_bf16_scalar(srow[n]);
        }
    }
}

// ---------------------------------------------------------------------------
// 12. Depatchify overlap-add: patches (B, H, W, C_out * k * k) BF16
//     -> out_nchw (B, C_out, H*r, W*r) float32 + bias (C_out,)
//     Matches ConvTranspose2d(kernel=k, stride=r, padding=(k-r)/2)
// ---------------------------------------------------------------------------
CK_EXPORT void depatchify_overlap_add_bf16(
    const uint16_t* patches, const float* bias, float* out_nchw,
    int B, int H, int W, int C_out, int r, int k)
{
    const int pad = (k - r) / 2;
    const int outH = H * r;
    const int outW = W * r;
    const int patch_stride = C_out * k * k;
    const int64_t out_c_stride = static_cast<int64_t>(outH) * outW;

    // Parallelize over (b, c, y_out) -> ZERO race conditions, no atomics!
    #pragma omp parallel for schedule(static)
    for (int bc = 0; bc < B * C_out; ++bc) {
        int b = bc / C_out;
        int c = bc % C_out;
        float bval = bias ? bias[c] : 0.0f;
        float* dst_plane = out_nchw + static_cast<int64_t>(bc) * out_c_stride;
        const uint16_t* p_b = patches + static_cast<int64_t>(b) * H * W * patch_stride;

        for (int y = 0; y < outH; ++y) {
            float* drow = dst_plane + static_cast<int64_t>(y) * outW;
            // Initialize row with bias
            for (int x = 0; x < outW; ++x) drow[x] = bval;

            // Find all token rows th such that th * r - pad <= y < th * r - pad + k
            int y_plus_pad = y + pad;
            int th_min = std::max(0, (y_plus_pad - k + 1 + r - 1) / r);
            int th_max = std::min(H - 1, y_plus_pad / r);
            for (int th = th_min; th <= th_max; ++th) {
                int ky = y_plus_pad - th * r;
                const uint16_t* p_row = p_b + static_cast<int64_t>(th) * W * patch_stride;
                for (int tw = 0; tw < W; ++tw) {
                    const uint16_t* p_tok = p_row + static_cast<int64_t>(tw) * patch_stride
                                            + (c * k + ky) * k;
                    int x0 = tw * r - pad;
                    int kx_start = std::max(0, -x0);
                    int kx_end = std::min(k, outW - x0);
                    for (int kx = kx_start; kx < kx_end; ++kx) {
                        drow[x0 + kx] += bf16_to_f32_scalar(p_tok[kx]);
                    }
                }
            }
        }
    }
}
