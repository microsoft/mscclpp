// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef KORPA_SM100_LOOPS_HPP_
#define KORPA_SM100_LOOPS_HPP_

#include <cstdint>

#include "alu.hpp"
#include "sched.hpp"
#include "sync.hpp"
#include "tma.hpp"
#include "tmem.hpp"
#include "umma.hpp"

namespace korpa::sm100 {

// 1-CTA BF16 SS UMMA K-loop (MMA consumer warp): drains `k_tiles` staged SMEM tiles into `tmem_d` using pure
// 32-bit `desc_smem_sw128_u16` arithmetic and commits `mbar_empty[stage]`.
template <uint32_t Stages, uint32_t KSubs, uint32_t StageAU16, uint32_t StageBU16, uint32_t SubAU16, uint32_t SubBU16,
          uint32_t BSbo16 = 64u>
__device__ __forceinline__ void loop_tma_umma_bf16_cta1(uint32_t tmem_d, uint32_t base_a_lo, uint32_t base_b_lo,
                                                        uint32_t mbar_full_base, uint32_t mbar_empty_base,
                                                        uint32_t idesc, uint32_t k_tiles, bool elected) {
  uint32_t stage = 0u;
  uint32_t phase = 0u;
  uint32_t acc_en = 0u;

#pragma unroll 1
  for (uint32_t k = 0u; k < k_tiles; ++k) {
    const uint32_t st8 = stage << 3;
    mbar_wait_parity_cta(mbar_full_base + st8, phase);
    if (elected) {
      const uint32_t off_a_stage = stage * StageAU16;
      const uint32_t off_b_stage = stage * StageBU16;
#pragma unroll
      for (uint32_t sub = 0u; sub < KSubs; ++sub) {
        const uint32_t off_a = off_a_stage + sub * SubAU16;
        const uint32_t off_b = off_b_stage + sub * SubBU16;
#pragma unroll
        for (uint32_t kb = 0u; kb < 4u; ++kb) {
          const uint32_t k_off = kb << 1;
          umma_mma_bf16_ss<1>(tmem_d, desc_smem_sw128_u16(base_a_lo, off_a + k_off),
                              desc_smem_sw128_u16(base_b_lo, off_b + k_off, BSbo16), idesc, acc_en);
          acc_en = 1u;
        }
      }
      umma_commit<1>(mbar_empty_base + st8);
    }
    ++stage;
    if (stage == Stages) {
      stage = 0u;
      phase ^= 1u;
    }
  }
}

// 2-CTA BF16 SS UMMA K-loop (leader CTA 0 elected MMA lane): issues 4x K16 `umma_mma_bf16_ss<2>` per K64 stage
// across a persistent `NumStages` ring, commits stage release + final accumulator arrival with `cta_mask = 0x3u`.
template <uint32_t NumStages, uint32_t StageAU16, uint32_t StageBU16>
__device__ __forceinline__ void loop_tma_umma_bf16_cta2(uint32_t tmem_col, uint32_t base_a_lo, uint32_t base_b_lo,
                                                        uint32_t mbar_full_base, uint32_t mbar_empty_base,
                                                        uint32_t mbar_acc, uint32_t idesc, uint32_t k_tiles,
                                                        uint32_t& stage, uint32_t& phase) {
  for (uint32_t k = 0u; k < k_tiles; ++k) {
    const uint32_t st8 = stage << 3;
    mbar_wait_parity_cta(mbar_full_base + st8, phase);
    umma_fence_after_sync();
    const uint32_t off_a = stage * StageAU16;
    const uint32_t off_b = stage * StageBU16;
#pragma unroll
    for (uint32_t kb = 0u; kb < 4u; ++kb) {
      const uint32_t k_off = kb << 1;
      const uint32_t acc = (k == 0u && kb == 0u) ? 0u : 1u;
      umma_mma_bf16_ss<2>(tmem_col, desc_smem_sw128_u16(base_a_lo, off_a + k_off),
                          desc_smem_sw128_u16(base_b_lo, off_b + k_off), idesc, acc);
    }
    umma_commit<2, true>(mbar_empty_base + st8, 0x3u);
    ++stage;
    if (stage == NumStages) {
      stage = 0u;
      phase ^= 1u;
    }
  }
  umma_commit<2, true>(mbar_acc, 0x3u);
}

// 2-CTA block-scaled MXFP4 x MXFP8 UTCCP + UTCQMMA K-loop (leader CTA 0 MMA warp): copies SFA + 2-row-atom SFB
// into TMEM via `utccp_cp_32x128b<2>` and issues 4x K32 `umma_mma_mxfp4_mxfp8<2>` with lookahead barrier checks.
template <uint32_t Stages, uint32_t StageAU16, uint32_t StageBU16>
__device__ __forceinline__ uint32_t loop_utccp_umma_mxfp4_mxfp8_cta2(uint32_t tmem_d, uint32_t tmem_sfa,
                                                                     uint32_t tmem_sfb, uint32_t base_a_lo,
                                                                     uint32_t base_b_lo, uint32_t base_sfa_lo,
                                                                     uint32_t base_sfb_lo, uint32_t mbar_full_base,
                                                                     uint32_t mbar_empty_base, uint32_t valid_rows,
                                                                     uint32_t k_tiles, bool issuer) {
  uint32_t hits = 0u;
  uint32_t stage = 0u;
  uint32_t phase = 0u;
  bool ready = (k_tiles == 0u) || mbar_try_wait_parity_cta(mbar_full_base, 0u);

  for (uint32_t k = 0u; k < k_tiles; ++k) {
    const uint32_t st8 = stage << 3;
    hits += mbar_test_wait_parity_cta(mbar_full_base + st8, phase, 1u) ? 1u : 0u;
    if (!ready) {
      mbar_wait_parity_cta(mbar_full_base + st8, phase);
    }
    const uint32_t next_stage = (stage + 1u == Stages) ? 0u : (stage + 1u);
    const uint32_t next_phase = phase ^ (next_stage == 0u ? 1u : 0u);
    ready = (k + 1u >= k_tiles) || mbar_try_wait_parity_cta(mbar_full_base + (next_stage << 3), next_phase);

    if (issuer) {
      utccp_cp_32x128b<2>(tmem_sfa, desc_smem_scale_u16(base_sfa_lo, stage * 32u));
      utccp_cp_32x128b<2>(tmem_sfb, desc_smem_scale_u16(base_sfb_lo, stage * 64u));
      utccp_cp_32x128b<2>(tmem_sfb + 4u, desc_smem_scale_u16(base_sfb_lo, stage * 64u + 32u));
      const uint32_t off_a = stage * StageAU16;
      const uint32_t off_b = stage * StageBU16;
#pragma unroll
      for (uint32_t kb = 0u; kb < 4u; ++kb) {
        const uint32_t sfa = tmem_sfa | (kb << 30);
        const uint32_t sfb = (tmem_sfb + 2u) | (kb << 30);
        const uint32_t idesc = desc_idesc_mxfp4_mxfp8(2u, valid_rows, sfa, sfb);
        const uint32_t k_off = kb << 1;
        umma_mma_mxfp4_mxfp8<2>(tmem_d, desc_smem_sw128_u16(base_a_lo, off_a + k_off),
                                desc_smem_sw128_u16(base_b_lo, off_b + k_off), idesc, sfa, sfb,
                                (k == 0u && kb == 0u) ? 0u : 1u);
      }
      umma_commit<2, true>(mbar_empty_base + st8, 0x3u);
    }
    stage = next_stage;
    phase = next_phase;
  }
  return hits;
}

// 1-CTA mixed-input FP8 E4M3 -> BF16 TMEM transform + TS-mode UMMA loop.
// Warps [0..3] unpack UE8M0 scales and E4M3 weights into `tmem_w` via `tmem_store_32x32b<8>`;
// warp 4 waits on `mbar_trans` and issues `umma_mma_bf16_ts<1>` + `umma_commit<1>`.
__device__ __forceinline__ void loop_umma_bf16_ts_cta1(uint32_t warp, uint32_t lane, uint32_t tmem_d, uint32_t tmem_w,
                                                       uint32_t base_b_lo, uint32_t mbar_trans, uint32_t mbar_done,
                                                       const uint32_t* packed_weights, const uint16_t* packed_scales,
                                                       uint32_t valid_rows, uint32_t k_tiles) {
  for (uint32_t k = 0u; k < k_tiles; ++k) {
    const uint32_t phase = k & 1u;
    if (warp < 4u) {
      const uint32_t expanded = cvt_ue8m0x2_to_bf16x2(packed_scales[k * 32u + lane]);
      uint32_t words[8];
      const uint32_t w_base = k * 128u + lane;
      const uint32_t w0 = packed_weights[w_base];
      words[0] = math_mul_bf16x2(cvt_e4m3x2_to_bf16x2(static_cast<uint16_t>(w0)), expanded);
      words[1] = math_mul_bf16x2(cvt_e4m3x2_to_bf16x2(static_cast<uint16_t>(w0 >> 16)), expanded);
#pragma unroll
      for (uint32_t i = 1u; i < 4u; ++i) {
        uint32_t lo, hi;
        cvt_e4m3x4_to_bf16x2x2(packed_weights[w_base + i * 32u], lo, hi);
        words[2u * i] = math_mul_bf16x2(lo, expanded);
        words[2u * i + 1u] = math_mul_bf16x2(hi, expanded);
      }
      tmem_store_32x32b<8>(tmem_w + ((warp * 32u) << 16), words);
      tmem_wait_store();
      bar_sync_cta(kTransformBarrierId, 128u);
      mbar_arrive_cta(mbar_trans);
    } else if (warp == 4u) {
      mbar_wait_parity_cta(mbar_trans, phase);
      if (warp_elect()) {
        const uint64_t desc_b = desc_smem_sw128_u16(base_b_lo, (k & 1u) * 512u);
        umma_mma_bf16_ts<1>(tmem_d, tmem_w, desc_b, desc_idesc_bf16(1u, valid_rows), k == 0u ? 0u : 1u);
        umma_commit<1>(mbar_done);
      }
    }
  }
}

// 4-warp epilogue drain loop: reads 128x128 FP32 TMEM accumulators in 8x16-row slices via `tmem_load_16x256b<2>`,
// converts to BF16x2, stores transposed via `stmatrix_store_x4_trans_b16`, and issues pipelined 2D TMA stores.
template <uint32_t BarrierId = kFirstUserBarrierId>
__device__ __forceinline__ void loop_tmem_store_bf16_cta(uint32_t tmem_base_addr, uint32_t smem_buf_base,
                                                         uint32_t st_base_off, const void* tmap_d, uint32_t mbar_empty,
                                                         uint32_t cta_rank, uint32_t base_m_idx, uint32_t base_n_idx,
                                                         bool is_store_lane, uint32_t& tma_stage_idx) {
#pragma unroll 1
  for (uint32_t s = 0u; s < 8u; ++s) {
    const uint32_t tmem_addr = tmem_base_addr | (s << 4);
    uint32_t top[8];
    uint32_t bot[8];
    tmem_load_16x256b<2>(tmem_addr, top);
    tmem_load_16x256b<2>(tmem_addr | 0x100000u, bot);
    tmem_wait_load();

    const uint32_t b0 = cvt_f32x2_to_bf16x2(__uint_as_float(top[0]), __uint_as_float(top[1]));
    const uint32_t b1 = cvt_f32x2_to_bf16x2(__uint_as_float(top[2]), __uint_as_float(top[3]));
    const uint32_t b2 = cvt_f32x2_to_bf16x2(__uint_as_float(bot[0]), __uint_as_float(bot[1]));
    const uint32_t b3 = cvt_f32x2_to_bf16x2(__uint_as_float(bot[2]), __uint_as_float(bot[3]));
    const uint32_t b4 = cvt_f32x2_to_bf16x2(__uint_as_float(top[4]), __uint_as_float(top[5]));
    const uint32_t b5 = cvt_f32x2_to_bf16x2(__uint_as_float(top[6]), __uint_as_float(top[7]));
    const uint32_t b6 = cvt_f32x2_to_bf16x2(__uint_as_float(bot[4]), __uint_as_float(bot[5]));
    const uint32_t b7 = cvt_f32x2_to_bf16x2(__uint_as_float(bot[6]), __uint_as_float(bot[7]));

    if (s == 7u) {
      umma_fence_before_sync();
    }
    if (is_store_lane) {
      tma_wait_store_read<1>();
    }
    bar_sync_cta(BarrierId, 128u);
    if (s == 7u && is_store_lane) {
      if (cta_rank == 0u) {
        mbar_arrive_cta(mbar_empty);
      } else {
        mbar_arrive_peer(mbar_empty, 0u);
      }
    }

    const uint32_t st_stage = st_base_off + (tma_stage_idx << 12);
    stmatrix_store_x4_trans_b16(st_stage, b0, b1, b2, b3);
    stmatrix_store_x4_trans_b16(st_stage + 1024u, b4, b5, b6, b7);
    fence_async_smem_cta();
    bar_sync_cta(BarrierId, 128u);

    if (is_store_lane) {
      const uint32_t tma_src = smem_buf_base + (tma_stage_idx << 12);
      const int32_t dst_m = static_cast<int32_t>(base_m_idx | (s << 4));
      tma_store_2d_cta(tmap_d, tma_src, static_cast<int32_t>(base_n_idx), dst_m);
      tma_store_2d_cta(tmap_d, tma_src + 2048u, static_cast<int32_t>(base_n_idx | 64u), dst_m);
      tma_commit_store();
    }
    tma_stage_idx ^= 1u;
  }
}

// 2-CTA Cluster Launch Control dynamic work-stealing step: leader CTA 0 broadcasts a cancellation request across the
// cluster, all CTAs wait on their local `mbar_clc`, decode `(cta_x, cta_y, cta_z)`, and fence SMEM for reuse.
__device__ __forceinline__ bool loop_clc_sched_cluster(uint32_t clc_resp_addr, uint32_t clc_mbar_addr,
                                                       uint32_t cta_rank, uint32_t& phase, uint32_t& cta_x,
                                                       uint32_t& cta_y, uint32_t& cta_z) {
  if (warp_elect()) {
    mbar_arrive_tx_cta(clc_mbar_addr, 16u);
    if (cta_rank == 0u) {
      clc_try_cancel<true>(clc_resp_addr, clc_mbar_addr);
    }
  }
  mbar_wait_parity_cta(clc_mbar_addr, phase);
  phase ^= 1u;
  const bool valid = clc_query_cancel_cta(clc_resp_addr, cta_x, cta_y, cta_z);
  fence_async_smem_cta();
  return valid;
}

// 2-CTA indexed Gather4 TMA load + unscaled FP8 SS UMMA + 2D/3D TMA atomic reduce-add combine recipe.
__device__ __forceinline__ void loop_gather4_reduce_cta2(uint32_t warp, uint32_t cta_rank, uint32_t tmem_d,
                                                         uint32_t smem_a, uint32_t smem_b, uint32_t smem_out,
                                                         uint32_t mbar_full, uint32_t mbar_empty, const void* tmap_a,
                                                         const void* tmap_b, const void* tmap_out2d,
                                                         const void* tmap_out3d, const int32_t* row_idx,
                                                         uint32_t valid_rows, int32_t expert) {
  if (warp == 0u && warp_elect()) {
    if (cta_rank == 0u) {
      mbar_arrive_tx_cta(mbar_full, 32768u);
    }
    const int32_t r0 = row_idx[0];
    const int32_t r1 = row_idx[1];
    const int32_t r2 = row_idx[2];
    const int32_t r3 = row_idx[3];
    tma_load_2d_gather4<2>(smem_a, tmap_a, mbar_full, 0, r0, r1, r2, r3);
    tma_load_2d_gather4<2, true>(smem_b, tmap_b, mbar_full, 0, r0, r1, r2, r3, 0x3u);
  } else if (warp == 1u && cta_rank == 0u) {
    mbar_wait_parity_cta(mbar_full, 0u);
    if (warp_elect()) {
      const uint32_t base_a = desc_base_lo_smem(smem_a);
      const uint32_t base_b = desc_base_lo_smem(smem_b);
      const uint32_t idesc = desc_idesc_f8f6f4(2u, valid_rows, kUmmaFmtE4m3, kUmmaFmtE5m2);
#pragma unroll
      for (uint32_t kb = 0u; kb < 4u; ++kb) {
        umma_mma_f8f6f4_ss<2>(tmem_d, desc_smem_sw128_u16(base_a, kb << 1), desc_smem_sw128_u16(base_b, kb << 1), idesc,
                              kb == 0u ? 0u : 1u);
      }
      umma_commit<2, true>(mbar_empty, 0x3u);
    }
  } else if (warp == 2u) {
    mbar_wait_parity_cta(mbar_empty, 0u);
    fence_async_smem_cta();
    if (warp_elect()) {
      tma_reduce_add_2d_cta(tmap_out2d, smem_out, 0, 0);
      tma_reduce_add_3d_cta(tmap_out3d, smem_out, 0, 0, expert);
      tma_commit_store();
      tma_wait_store_read<0>();
    }
  }
}

// Attention O-accumulator in-place FP32 TMEM rescaling (32-col chunks, HeadDim multiple of 32).
template <uint32_t HeadDim = 128u>
__device__ __forceinline__ void loop_attn_rescale_o_cta(uint32_t tmem_o_row, float corr) {
  static_assert(HeadDim >= 32u && (HeadDim % 32u) == 0u, "loop_attn_rescale_o_cta requires HeadDim multiple of 32");
  const float2 c2 = make_float2(corr, corr);
  uint32_t buf[32];
#pragma unroll
  for (uint32_t chunk = 0u; chunk < (HeadDim >> 5); ++chunk) {
    tmem_load_32x32b<32>(tmem_o_row + (chunk << 5), buf);
    tmem_wait_load();
#pragma unroll
    for (uint32_t j = 0u; j < 32u; j += 2u) {
      const float2 v = math_mul_f32x2<false>(make_float2(__uint_as_float(buf[j]), __uint_as_float(buf[j + 1u])), c2);
      buf[j] = __float_as_uint(v.x);
      buf[j + 1u] = __float_as_uint(v.y);
    }
    tmem_store_32x32b<32>(tmem_o_row + (chunk << 5), buf);
  }
  tmem_wait_store();
}

// Attention O-accumulator drain from FP32 TMEM to SW128-swizzled BF16 SMEM (D=128 split into two 64-col 16 KB slabs).
__device__ __forceinline__ void loop_attn_drain_o_cta(uint32_t tmem_o_row, uint8_t* smem_o_buf, uint32_t row_in_tile,
                                                      float inv_sum) {
  const float2 inv2 = make_float2(inv_sum, inv_sum);
  const uint32_t row_sw = row_in_tile & 7u;
  uint32_t o_chunk[32];
#pragma unroll
  for (uint32_t slab = 0u; slab < 2u; ++slab) {
    uint8_t* slab_row = smem_o_buf + (slab << 14) + (row_in_tile << 7);
#pragma unroll
    for (uint32_t c = 0u; c < 2u; ++c) {
      tmem_load_32x32b<32>(tmem_o_row + (slab << 6) + (c << 5), o_chunk);
      tmem_wait_load();
#pragma unroll
      for (uint32_t s = 0u; s < 4u; ++s) {
        const uint32_t b = s << 3;
        const float2 f01 = math_mul_f32x2<false>(
            make_float2(__uint_as_float(o_chunk[b + 0u]), __uint_as_float(o_chunk[b + 1u])), inv2);
        const float2 f23 = math_mul_f32x2<false>(
            make_float2(__uint_as_float(o_chunk[b + 2u]), __uint_as_float(o_chunk[b + 3u])), inv2);
        const float2 f45 = math_mul_f32x2<false>(
            make_float2(__uint_as_float(o_chunk[b + 4u]), __uint_as_float(o_chunk[b + 5u])), inv2);
        const float2 f67 = math_mul_f32x2<false>(
            make_float2(__uint_as_float(o_chunk[b + 6u]), __uint_as_float(o_chunk[b + 7u])), inv2);
        const uint4 v = make_uint4(cvt_f32x2_to_bf16x2(f01.x, f01.y), cvt_f32x2_to_bf16x2(f23.x, f23.y),
                                   cvt_f32x2_to_bf16x2(f45.x, f45.y), cvt_f32x2_to_bf16x2(f67.x, f67.y));
        *reinterpret_cast<uint4*>(slab_row + ((((c << 2) + s) ^ row_sw) << 4)) = v;
      }
    }
  }
}

}  // namespace korpa::sm100

#endif  // KORPA_SM100_LOOPS_HPP_
