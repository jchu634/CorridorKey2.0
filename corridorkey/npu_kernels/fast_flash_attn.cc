// Ultra-fast AIE2P FlashAttention v4 kernel:
// - Uses ATB's exact 2-stream interleaved 2x2 bfp16ebs8 MMUL idiom (aie_dm_resource::a/b/c)
// - Persistent sliding K and V streams (zero inner .seek())
// - Interleaved Q (q0,q1), K (k0,k1), P (p0,p1), V (d0,d1) -> 2 streams instead of 4!
// - Fast-path skip of 2-limb O-rescaling when m_new == m_old (~90% of K-blocks!)
// - 32-byte aligned 16-row state_m / state_l loads/stores (zero scalar copy loops!)

#include <aie_api/aie.hpp>
#include <stdint.h>
#include "aie_kernel_utils.h"

#ifndef HEAD_DIM
#define HEAD_DIM 80
#endif

#ifndef TILE_BQ
#define TILE_BQ 32
#endif

static constexpr int BQ = TILE_BQ;
static constexpr int BK = 64;
static constexpr int D = HEAD_DIM;
static constexpr int D8 = D / 8;        // 8, 10, or 12 (always even!)
static constexpr int D16 = D / 16;      // 4, 5, or 6
static constexpr int K8 = BK / 8;       // 8
static constexpr int K16 = BK / 16;     // 4
static constexpr int Q16 = BQ / 16;     // 2 or 4
static constexpr bfloat16 kLog2E = (bfloat16)1.4426950408889634f;
static constexpr bfloat16 kNegInfBf16 = (bfloat16)(-1e30f);

using MMUL = aie::mmul<8, 8, 8, bfp16ebs8>;
template <aie_dm_resource R>
using InBfpStream = aie::block_vector_restrict_input_buffer_stream<bfp16ebs8, 64, R>;
template <aie_dm_resource R>
using OutBfpStream = aie::block_vector_output_buffer_stream<bfp16ebs8, 64, R>;

#ifdef USE_HW_EXP2
static inline __attribute__((always_inline)) aie::vector<bfloat16, 32>
fast_exp2_32(aie::vector<float, 32> x) {
  x = aie::max(x, aie::broadcast<float, 32>(-126.0f));
  return aie::exp2<bfloat16>(x);
}
#else
static inline __attribute__((always_inline)) aie::vector<bfloat16, 32>
fast_exp2_32(aie::vector<float, 32> x) {
  x = aie::max(x, aie::broadcast<float, 32>(-126.0f));
  const auto magic = aie::broadcast<float, 32>(12582912.0f);
  const auto xm = aie::add(x, magic);
  const auto k = aie::sub(xm.cast_to<int32_t>(),
                          aie::broadcast<int32_t, 32>(0x4b400000));
  aie::accum<accfloat, 32> fa;
  fa.from_vector(aie::sub(x, aie::sub(xm, magic)));
  const aie::vector<bfloat16, 32> f = fa.template to_vector<bfloat16>();

  aie::accum<accfloat, 32> t(aie::broadcast<float, 32>(0.2402265069f));
  t = aie::mac(t, f, aie::broadcast<bfloat16, 32>((bfloat16)0.0555041087f));
  aie::accum<accfloat, 32> t2(aie::broadcast<float, 32>(0.6931471805f));
  t2 = aie::mac(t2, f, t.template to_vector<bfloat16>());
  aie::accum<accfloat, 32> t3(aie::broadcast<float, 32>(1.0f));
  t3 = aie::mac(t3, f, t2.template to_vector<bfloat16>());

  aie::accum<accfloat, 32> r;
  r.from_vector(aie::max(aie::add(t3.template to_vector<float>().cast_to<int32_t>(),
                                  aie::upshift(k, 23)),
                         aie::zeros<int32_t, 32>())
                    .cast_to<float>());
  return r.template to_vector<bfloat16>();
}
#endif

static inline __attribute__((always_inline)) aie::vector<bfloat16, 64>
fast_exp2_64(aie::vector<float, 64> x) {
  return aie::concat(fast_exp2_32(x.template extract<32>(0)),
                     fast_exp2_32(x.template extract<32>(1)));
}

static inline __attribute__((always_inline)) aie::vector<bfloat16, 64>
bcast_8x8_rows_v(aie::vector<bfloat16, 8> v8) {
  aie::vector<bfloat16, 64> v;
  AIE_LOOP_UNROLL_FULL
  for (int r = 0; r < 8; ++r) {
    v.insert(r, aie::broadcast<bfloat16, 8>(v8[r]));
  }
  return v;
}

static inline __attribute__((always_inline)) aie::vector<bfloat16, 8>
reduce_max_8x8_rows(aie::vector<bfloat16, 64> v) {
  auto m4 = aie::max(aie::filter_even(v, 1), aie::filter_odd(v, 1));
  auto m2 = aie::max(aie::filter_even(m4, 1), aie::filter_odd(m4, 1));
  return aie::max(aie::filter_even(m2, 1), aie::filter_odd(m2, 1));
}

static inline __attribute__((always_inline)) aie::vector<float, 8>
reduce_sum_8x8_rows(aie::vector<float, 64> v) {
  auto m4 = aie::add(aie::filter_even(v, 1), aie::filter_odd(v, 1));
  auto m2 = aie::add(aie::filter_even(m4, 1), aie::filter_odd(m4, 1));
  return aie::add(aie::filter_even(m2, 1), aie::filter_odd(m2, 1));
}

static inline __attribute__((always_inline)) aie::accum<accfloat, 64>
rescale_o_block(const float *pO,
                aie::vector<bfloat16, 64> corr_bcast,
                aie::vector<bfloat16, 64> v_ones) {
  aie::accum<accfloat, 64> Y(aie::load_v<64>(pO));
  aie::vector<bfloat16, 64> y_hi = Y.template to_vector<bfloat16>();
  aie::vector<bfloat16, 64> y_lo =
      aie::msc(Y, y_hi, v_ones).template to_vector<bfloat16>();
  aie::accum<accfloat, 64> R = aie::mul(y_hi, corr_bcast);
  return aie::mac(R, y_lo, corr_bcast);
}

static __attribute__((noinline)) void
mask_tail_scores(bfloat16 *__restrict S0_blk,
                 bfloat16 *__restrict S1_blk,
                 const int32_t valid_keys) {
  for (int bc = 0; bc < K8; ++bc) {
    int col_base = bc * 8;
    if (col_base + 8 <= valid_keys) continue;
    bfloat16 *b0 = S0_blk + bc * 64;
    bfloat16 *b1 = S1_blk + bc * 64;
    for (int c = 0; c < 8; ++c) {
      if (col_base + c >= valid_keys) {
        for (int r = 0; r < 8; ++r) {
          b0[r * 8 + c] = kNegInfBf16;
          b1[r * 8 + c] = kNegInfBf16;
        }
      }
    }
  }
}

extern "C" {

void flash_attn_init(float *__restrict o_acc,
                     bfloat16 *__restrict state_m,
                     float *__restrict state_l) {
  aie::vector<bfloat16, 32> neg_inf = aie::broadcast<bfloat16, 32>(kNegInfBf16);
  aie::vector<float, 32> zeros = aie::zeros<float, 32>();
  for (int i = 0; i < BQ / 32; ++i) {
    aie::store_v(state_m + i * 32, neg_inf);
    aie::store_v(state_l + i * 32, zeros);
  }
  float *__restrict p = o_acc;
  constexpr int total_vecs = (BQ * D) / 32;
  AIE_LOOP_MIN_ITERATION_COUNT(total_vecs)
  for (int i = 0; i < total_vecs; ++i) {
    aie::store_v(p, zeros);
    p += 32;
  }
}

// scratch: 3200 bytes = 800 int32s (64B aligned):
//   S0_blk: 1024 B (256 int32s)
//   S1_blk: 1024 B (256 int32s)
//   P_interleaved: 1152 B (288 int32s) = K8 * 2 bfp16 blocks
void flash_attn_step(const int32_t *__restrict q_i32,
                     const int32_t *__restrict kv_i32,
                     float *__restrict o_acc,
                     bfloat16 *__restrict state_m,
                     float *__restrict state_l,
                     int32_t *__restrict scratch,
                     const int32_t valid_keys) {
  event0();
  aie::set_rounding(aie::rounding_mode::conv_even);

  const bfp16ebs8 *pQ_base = reinterpret_cast<const bfp16ebs8 *>(q_i32);
  const bfp16ebs8 *pKV_base = reinterpret_cast<const bfp16ebs8 *>(kv_i32);
  constexpr int k_total_blocks = K8 * D8;

  bfloat16 *__restrict S0_blk = reinterpret_cast<bfloat16 *>(scratch);
  bfloat16 *__restrict S1_blk = reinterpret_cast<bfloat16 *>(scratch + 256);
  bfp16ebs8 *pP_base = reinterpret_cast<bfp16ebs8 *>(scratch + 512);

  const aie::vector<bfloat16, 64> v_ones =
      aie::broadcast<bfloat16, 64>((bfloat16)1.0f);

  for (int qp = 0; qp < Q16; ++qp) {
    // 1. QK^T: (16 x D) @ (D x 64) using ATB's 2-stream interleaved 2x2 MMUL!
    aie::vector<bfloat16, 64> s0_max = aie::broadcast<bfloat16, 64>(kNegInfBf16);
    aie::vector<bfloat16, 64> s1_max = aie::broadcast<bfloat16, 64>(kNegInfBf16);

    InBfpStream<aie_dm_resource::b> k_stream(pKV_base);
    for (int kp = 0; kp < K16; ++kp) {
      InBfpStream<aie_dm_resource::a> q_stream(pQ_base);
      const int q_off = qp * (2 * D8);
      q_stream.seek(q_off & ~7);
      for (int sk = 0; sk < (q_off & 7); ++sk) {
        (void)q_stream.pop();
      }

      MMUL acc00, acc01, acc10, acc11;
      {
        auto K0 = k_stream.pop();
        auto K1 = k_stream.pop();
        auto Q0 = q_stream.pop();
        auto Q1 = q_stream.pop();
        acc00.mul(Q0, aie::op_transpose(K0));
        acc01.mul(Q0, aie::op_transpose(K1));
        acc10.mul(Q1, aie::op_transpose(K0));
        acc11.mul(Q1, aie::op_transpose(K1));
      }
      AIE_LOOP_UNROLL_FULL
      for (int d = 1; d < D8; ++d) {
        aie::block_vector<bfp16ebs8, 64> Q0, Q1, K0, K1;
        if ((d & 3) == 0) {
          K0 = k_stream.pop();
          K1 = k_stream.pop();
          Q0 = q_stream.pop();
          Q1 = q_stream.pop();
        } else {
          Q0 = q_stream.pop();
          Q1 = q_stream.pop();
          K0 = k_stream.pop();
          K1 = k_stream.pop();
        }
        acc00.mac(Q0, aie::op_transpose(K0));
        acc01.mac(Q0, aie::op_transpose(K1));
        acc10.mac(Q1, aie::op_transpose(K0));
        acc11.mac(Q1, aie::op_transpose(K1));
      }
      auto s00 = acc00.template to_vector<bfloat16>();
      auto s01 = acc01.template to_vector<bfloat16>();
      auto s10 = acc10.template to_vector<bfloat16>();
      auto s11 = acc11.template to_vector<bfloat16>();
      aie::store_v(S0_blk + (kp * 2) * 64, s00);
      aie::store_v(S0_blk + (kp * 2 + 1) * 64, s01);
      aie::store_v(S1_blk + (kp * 2) * 64, s10);
      aie::store_v(S1_blk + (kp * 2 + 1) * 64, s11);
      s0_max = aie::max(s0_max, aie::max(s00, s01));
      s1_max = aie::max(s1_max, aie::max(s10, s11));
    }

    if (__builtin_expect(valid_keys < BK, 0)) {
      mask_tail_scores(S0_blk, S1_blk, valid_keys);
      s0_max = aie::broadcast<bfloat16, 64>(kNegInfBf16);
      s1_max = aie::broadcast<bfloat16, 64>(kNegInfBf16);
      for (int bc = 0; bc < K8; ++bc) {
        s0_max = aie::max(s0_max, aie::load_v<64>(S0_blk + bc * 64));
        s1_max = aie::max(s1_max, aie::load_v<64>(S1_blk + bc * 64));
      }
    }

    // 2. Online softmax for all 16 rows at once -> interleaved P_bfp!
    aie::vector<bfloat16, 16> bmax_16 = aie::concat(
        reduce_max_8x8_rows(s0_max), reduce_max_8x8_rows(s1_max));
    aie::vector<bfloat16, 16> m_old_16 = aie::load_v<16>(state_m + qp * 16);
    aie::vector<bfloat16, 16> m_new_16 = aie::max(bmax_16, m_old_16);
    const bool need_rescale = !aie::eq(m_new_16, m_old_16).full();

    aie::vector<bfloat16, 64> m0_bcast = bcast_8x8_rows_v(m_new_16.template extract<8>(0));
    aie::vector<bfloat16, 64> m1_bcast = bcast_8x8_rows_v(m_new_16.template extract<8>(1));

    OutBfpStream<aie_dm_resource::a> p_out(pP_base);
    aie::accum<accfloat, 64> p0_sum = aie::zeros<accfloat, 64>();
    aie::accum<accfloat, 64> p1_sum = aie::zeros<accfloat, 64>();
    AIE_LOOP_MIN_ITERATION_COUNT(K8)
    for (int bc = 0; bc < K8; ++bc) {
      auto sv0 = aie::load_v<64>(S0_blk + bc * 64);
      auto sv1 = aie::load_v<64>(S1_blk + bc * 64);
      aie::accum<accfloat, 64> arg0 = aie::mul(aie::sub(sv0, m0_bcast), kLog2E);
      aie::accum<accfloat, 64> arg1 = aie::mul(aie::sub(sv1, m1_bcast), kLog2E);
      auto pv0 = fast_exp2_64(arg0.template to_vector<float>());
      auto pv1 = fast_exp2_64(arg1.template to_vector<float>());
      p0_sum = aie::add(p0_sum, pv0);
      p1_sum = aie::add(p1_sum, pv1);
      p_out.push(aie::accum<accfloat, 64>(pv0).template to_vector<bfp16ebs8>());
      p_out.push(aie::accum<accfloat, 64>(pv1).template to_vector<bfp16ebs8>());
    }

    aie::vector<float, 16> block_l_16 = aie::concat(
        reduce_sum_8x8_rows(p0_sum.template to_vector<float>()),
        reduce_sum_8x8_rows(p1_sum.template to_vector<float>()));

    float __aie_dm_resource_c *__restrict pO0 =
        (float __aie_dm_resource_c *__restrict)(o_acc + (qp * 2) * D8 * 64);
    float __aie_dm_resource_c *__restrict pO1 =
        (float __aie_dm_resource_c *__restrict)(o_acc + (qp * 2 + 1) * D8 * 64);

    InBfpStream<aie_dm_resource::b> v_stream(pKV_base);
    v_stream.seek(k_total_blocks);

    if (__builtin_expect(!need_rescale, 1)) {
      // FAST PATH (~90% of all K blocks): m_new == m_old, corr == 1.0!
      aie::store_v(state_l + qp * 16,
                   aie::add(aie::load_v<16>(state_l + qp * 16), block_l_16));

      for (int dp = 0; dp < D16; ++dp) {
        MMUL o00(aie::accum<accfloat, 64>(aie::load_v<64>(pO0 + (dp * 2) * 64)));
        MMUL o01(aie::accum<accfloat, 64>(aie::load_v<64>(pO0 + (dp * 2 + 1) * 64)));
        MMUL o10(aie::accum<accfloat, 64>(aie::load_v<64>(pO1 + (dp * 2) * 64)));
        MMUL o11(aie::accum<accfloat, 64>(aie::load_v<64>(pO1 + (dp * 2 + 1) * 64)));

        InBfpStream<aie_dm_resource::a> p_stream(pP_base);
        AIE_LOOP_UNROLL_FULL
        for (int k = 0; k < K8; ++k) {
          aie::block_vector<bfp16ebs8, 64> P0, P1, V0, V1;
          if ((k & 3) == 0) {
            V0 = v_stream.pop();
            V1 = v_stream.pop();
            P0 = p_stream.pop();
            P1 = p_stream.pop();
          } else {
            P0 = p_stream.pop();
            P1 = p_stream.pop();
            V0 = v_stream.pop();
            V1 = v_stream.pop();
          }
          o00.mac(P0, aie::op_transpose(V0));
          o01.mac(P0, aie::op_transpose(V1));
          o10.mac(P1, aie::op_transpose(V0));
          o11.mac(P1, aie::op_transpose(V1));
        }

        aie::store_v(pO0 + (dp * 2) * 64, o00.template to_vector<float>());
        aie::store_v(pO0 + (dp * 2 + 1) * 64, o01.template to_vector<float>());
        aie::store_v(pO1 + (dp * 2) * 64, o10.template to_vector<float>());
        aie::store_v(pO1 + (dp * 2 + 1) * 64, o11.template to_vector<float>());
      }
    } else {
      // SLOW PATH (~10% of K blocks): update state_m and rescale l & O_acc
      aie::store_v(state_m + qp * 16, m_new_16);
      aie::vector<bfloat16, 32> m_diff_32 = aie::sub(
          m_old_16.template grow<32>(), m_new_16.template grow<32>());
      aie::accum<accfloat, 32> corr_arg = aie::mul(m_diff_32, kLog2E);
      aie::vector<bfloat16, 16> corr_16 =
          fast_exp2_32(corr_arg.template to_vector<float>()).template extract<16>(0);

      aie::accum<accfloat, 16> l_old_acc(aie::load_v<16>(state_l + qp * 16));
      aie::vector<bfloat16, 16> l_hi = l_old_acc.template to_vector<bfloat16>();
      aie::vector<bfloat16, 16> l_lo =
          aie::msc(l_old_acc, l_hi, aie::broadcast<bfloat16, 16>((bfloat16)1.0f))
              .template to_vector<bfloat16>();
      aie::accum<accfloat, 16> l_new_acc(block_l_16);
      l_new_acc = aie::mac(l_new_acc, l_hi, corr_16);
      l_new_acc = aie::mac(l_new_acc, l_lo, corr_16);
      aie::store_v(state_l + qp * 16, l_new_acc.template to_vector<float>());

      aie::vector<bfloat16, 64> corr0_bcast = bcast_8x8_rows_v(corr_16.template extract<8>(0));
      aie::vector<bfloat16, 64> corr1_bcast = bcast_8x8_rows_v(corr_16.template extract<8>(1));

      for (int dp = 0; dp < D16; ++dp) {
        MMUL o00(rescale_o_block(pO0 + (dp * 2) * 64, corr0_bcast, v_ones));
        MMUL o01(rescale_o_block(pO0 + (dp * 2 + 1) * 64, corr0_bcast, v_ones));
        MMUL o10(rescale_o_block(pO1 + (dp * 2) * 64, corr1_bcast, v_ones));
        MMUL o11(rescale_o_block(pO1 + (dp * 2 + 1) * 64, corr1_bcast, v_ones));

        InBfpStream<aie_dm_resource::a> p_stream(pP_base);
        AIE_LOOP_UNROLL_FULL
        for (int k = 0; k < K8; ++k) {
          aie::block_vector<bfp16ebs8, 64> P0, P1, V0, V1;
          if ((k & 3) == 0) {
            V0 = v_stream.pop();
            V1 = v_stream.pop();
            P0 = p_stream.pop();
            P1 = p_stream.pop();
          } else {
            P0 = p_stream.pop();
            P1 = p_stream.pop();
            V0 = v_stream.pop();
            V1 = v_stream.pop();
          }
          o00.mac(P0, aie::op_transpose(V0));
          o01.mac(P0, aie::op_transpose(V1));
          o10.mac(P1, aie::op_transpose(V0));
          o11.mac(P1, aie::op_transpose(V1));
        }

        aie::store_v(pO0 + (dp * 2) * 64, o00.template to_vector<float>());
        aie::store_v(pO0 + (dp * 2 + 1) * 64, o01.template to_vector<float>());
        aie::store_v(pO1 + (dp * 2) * 64, o10.template to_vector<float>());
        aie::store_v(pO1 + (dp * 2 + 1) * 64, o11.template to_vector<float>());
      }
    }
  }
  event1();
}

void flash_attn_finish(const float *__restrict o_acc,
                       bfloat16 *__restrict out_bf16,
                       const float *__restrict state_l) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  const aie::vector<bfloat16, 64> v_ones =
      aie::broadcast<bfloat16, 64>((bfloat16)1.0f);
  for (int q8 = 0; q8 < BQ / 8; ++q8) {
    aie::vector<bfloat16, 8> inv_v;
    for (int r = 0; r < 8; ++r) {
      inv_v[r] = (bfloat16)aie::inv(state_l[q8 * 8 + r]);
    }
    aie::vector<bfloat16, 64> inv_bcast = bcast_8x8_rows_v(inv_v);
    const float *__restrict pO = o_acc + q8 * D8 * 64;
    for (int d = 0; d < D8; d += 2) {
      aie::accum<accfloat, 64> Y0(aie::load_v<64>(pO + d * 64));
      aie::vector<bfloat16, 64> y0_hi = Y0.template to_vector<bfloat16>();
      aie::vector<bfloat16, 64> y0_lo =
          aie::msc(Y0, y0_hi, v_ones).template to_vector<bfloat16>();
      aie::accum<accfloat, 64> res0 = aie::mul(y0_hi, inv_bcast);
      res0 = aie::mac(res0, y0_lo, inv_bcast);
      auto out0 = res0.template to_vector<bfloat16>();

      aie::accum<accfloat, 64> Y1(aie::load_v<64>(pO + (d + 1) * 64));
      aie::vector<bfloat16, 64> y1_hi = Y1.template to_vector<bfloat16>();
      aie::vector<bfloat16, 64> y1_lo =
          aie::msc(Y1, y1_hi, v_ones).template to_vector<bfloat16>();
      aie::accum<accfloat, 64> res1 = aie::mul(y1_hi, inv_bcast);
      res1 = aie::mac(res1, y1_lo, inv_bcast);
      auto out1 = res1.template to_vector<bfloat16>();

      AIE_LOOP_UNROLL_FULL
      for (int r = 0; r < 8; ++r) {
        aie::store_v(out_bf16 + (q8 * 8 + r) * D + d * 8,
                     aie::concat(out0.template extract<8>(r),
                                 out1.template extract<8>(r)));
      }
    }
  }
}

}  // extern "C"
