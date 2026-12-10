// ZenQSA-Metal — Standalone Metal 4 MPP QSA Sparse Attention Kernels
// Copyright (c) 2026 ZenCompute Contributors
// Licensed under the Apache License, Version 2.0.
//
// Implements Qwen4 QSA tile-union sparse paged attention on Apple Silicon Metal 4
// (M5/M6 Apple10+ INT8-query `q8q` and M3/M4 Apple9+ vectorized BF16-query `q8`):
//   - GQA-8  (M=64, 8 query rows x 8 heads/KV, D=256): Qwen4-35B-A3B
//   - GQA-12 (M=96, 8 query rows x 12 heads/KV, D=256): Qwen3.8-Flash-Next
//
// Key design points:
//   1. On-the-fly per-row INT8 query quantization (`q8q`) directly into the split's
//      `partials` slot (zero extra workspace allocation).
//   2. Register-held per-pass `score_scale` (+0 B TGEM: 21.6 KiB for G=8, 28.1 KiB for G=12).
//   3. 4-barrier overlapped metadata loading: pre-loads step 0 metadata and folds the
//      one-time `mem_device` fence into that single pre-loop barrier (zero per-step
//      branch), then overlaps next-step metadata loads with PV.
//   4. Non-unrolled 2-pass softmax loop on M=96 (avoids M5 register pressure regression)
//      with `vec<Score, 4>` / `float4` / `bfloat4` vectorized softmax.

#include "qsa_types.h"

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>

using namespace metal;
using namespace mpp::tensor_ops;

namespace {

constant constexpr uint kLanesPerRow = 4u;
constant constexpr uint kTokensPerLane = 8u;
constant constexpr uint kStepBlocks = QSA_STEP_BLOCKS_INT8;
constant constexpr uint kStepTokens = QSA_STEP_TOKENS_INT8;

inline uint qsa_split_entries(uint count, uint splits) {
  const uint units = (count + QSA_PARTITION_BLOCKS - 1u) / QSA_PARTITION_BLOCKS;
  const uint used = clamp(max((count + QSA_SPLIT_BLOCKS - 1u) / QSA_SPLIT_BLOCKS,
                              min(QSA_MIN_SPLITS, units)),
                          1u, splits);
  const uint share = (count + used - 1u) / used;
  return ((share + QSA_PARTITION_BLOCKS - 1u) / QSA_PARTITION_BLOCKS) * QSA_PARTITION_BLOCKS;
}

inline uint qsa_written_splits(uint count, uint splits) {
  const uint per_split = qsa_split_entries(count, splits);
  return per_split ? (count + per_split - 1u) / per_split : 0u;
}

inline uint qsa_history_blocks(uint first_position, uint active_rows) {
  return (first_position + active_rows + QSA_BLOCK_TOKENS - 1u) / QSA_BLOCK_TOKENS;
}

// Per-row symmetric INT8 query quantization across the 4 softmax lanes of each
// fused row (64 dims/lane for D=256). Writes INT8 codes directly into `codes`
// (reusing the split's `partials` slot) and returns the row's dequantization scale
// in a register (NaN if any element in the row is non-finite).
template <uint M, uint HeadDim>
inline float qsa_quantize_query_row_lanes(device const bfloat *queries,
                                          device int8_t *codes,
                                          uint lane_index) {
  static_assert(kLanesPerRow == 4u, "two XOR shuffles reduce a 4-lane quad");
  constexpr uint Quarter = HeadDim / kLanesPerRow;
  static_assert(Quarter % 4u == 0u, "quarter head_dim must be a multiple of 4");
  if (lane_index >= kLanesPerRow * M)
    return 0.0f;

  const uint fused_row = lane_index / kLanesPerRow;
  const uint sub = lane_index % kLanesPerRow;
  const uint offset = fused_row * HeadDim + sub * Quarter;
  device const bfloat4 *src = reinterpret_cast<device const bfloat4 *>(queries + offset);

  float maximum = 0.0f;
  uint finite = 1u;
#pragma unroll
  for (uint i = 0; i < Quarter / 4u; ++i) {
    const float4 v = float4(src[i]);
    const bool4 ok = isfinite(v);
    finite &= uint(ok.x && ok.y && ok.z && ok.w);
    const float4 av = abs(v);
    maximum = max(maximum, max(max(av.x, av.y), max(av.z, av.w)));
  }

  maximum = max(maximum, simd_shuffle_xor(maximum, 1));
  maximum = max(maximum, simd_shuffle_xor(maximum, 2));
  finite &= simd_shuffle_xor(finite, 1);
  finite &= simd_shuffle_xor(finite, 2);

  device char4 *dst = reinterpret_cast<device char4 *>(codes + offset);
  if (!finite) {
#pragma unroll
    for (uint i = 0; i < Quarter / 4u; ++i)
      dst[i] = char4(0);
    return NAN;
  }
  if (maximum == 0.0f) {
#pragma unroll
    for (uint i = 0; i < Quarter / 4u; ++i)
      dst[i] = char4(0);
    return 0.0f;
  }

  const float scale = maximum * (1.0f / 127.0f);
  const float inv_scale = 127.0f / maximum;
#pragma unroll
  for (uint i = 0; i < Quarter / 4u; ++i) {
    const float4 qf = clamp(rint(float4(src[i]) * inv_scale), -127.0f, 127.0f);
    dst[i] = char4(int4(qf));
  }
  return scale;
}

template <uint M, uint HeadDim>
struct QsaSparseScratch {
  uint entries[kStepBlocks];
  uint pages[kStepBlocks];
  alignas(16) int8_t stage[kStepTokens * HeadDim];
  alignas(16) float key_scales[kStepTokens];
  alignas(16) float value_scales[kStepTokens];
  alignas(16) float scores[M * kStepTokens];
  alignas(16) bfloat probabilities[M * kStepTokens];
  float row_max[M];
  float row_sum[M];
  float previous_scale[M];
  atomic_uint rescale;
};

// Gather 8 sparse 4-token blocks (32 INT8 tokens x 256 dims = 8 KiB) from
// paged token-major KV storage into `stage` using 16-byte uint4 transfers.
template <uint HeadDim>
inline void qsa_gather_kv_stage(threadgroup int8_t *stage,
                                threadgroup const uint *entries,
                                threadgroup const uint *pages,
                                device const int8_t *kv_pages,
                                uint kv_head,
                                uint tid) {
  constexpr uint RowChunks = HeadDim / 16u;  // 16 uint4 chunks per INT8 token
  constexpr ulong PageStride = ulong(QSA_KV_HEADS) * QSA_PAGE_TOKENS * HeadDim;
  constexpr ulong HeadStride = ulong(QSA_PAGE_TOKENS) * HeadDim;
  const ulong head_offset = ulong(kv_head) * HeadStride;

  for (uint chunk = tid; chunk < kStepTokens * RowChunks; chunk += 256u) {
    const uint token = chunk / RowChunks;
    const uint slot = token / QSA_BLOCK_TOKENS;
    uint4 data = uint4(0);
    const uint entry = entries[slot];
    if (entry != QSA_NO_ENTRY) {
      const uint block = entry >> QSA_BLOCK_ROW_BITS;
      const uint page_token = (block % QSA_PAGE_BLOCKS) * QSA_BLOCK_TOKENS +
                              (token % QSA_BLOCK_TOKENS);
      const ulong base = ulong(pages[slot]) * PageStride + head_offset +
                         ulong(page_token) * HeadDim;
      data = reinterpret_cast<device const uint4 *>(kv_pages + base)[chunk % RowChunks];
    }
    reinterpret_cast<threadgroup uint4 *>(stage + token * HeadDim)[chunk % RowChunks] = data;
  }
}

// Online softmax for 8 consecutive tokens (2 blocks) of one fused row.
// Supports both baseline scalar loads/stores (`Vectorized = false`) and
// vectorized `vec<Score, 4>` / `float4` / `bfloat4` (`Vectorized = true`),
// plus `Score = float` (`q8`) or `Score = int` (`q8q`).
template <uint G, bool Vectorized, typename Score>
inline void qsa_sparse_softmax_lane(threadgroup const Score *scores,
                                    threadgroup bfloat *probabilities,
                                    threadgroup float *row_max,
                                    threadgroup float *row_sum,
                                    threadgroup float *previous_scale,
                                    threadgroup atomic_uint *rescale,
                                    threadgroup const float *key_scales,
                                    threadgroup const float *value_scales,
                                    threadgroup const uint *entries,
                                    float score_scale,
                                    uint first_position,
                                    uint active_rows,
                                    uint lane_index) {
  const uint fused_row = lane_index / kLanesPerRow;
  const uint column = (lane_index % kLanesPerRow) * kTokensPerLane;
  const uint row = min(fused_row / G, active_rows - 1u);
  const uint causal_end = first_position + row + 1u;

  uint allowed = 0u;
#pragma unroll
  for (uint slot = 0; slot < 2u; ++slot) {
    const uint entry = entries[column / QSA_BLOCK_TOKENS + slot];
    if (entry == QSA_NO_ENTRY || !((entry >> row) & 1u))
      continue;
    const uint first = (entry >> QSA_BLOCK_ROW_BITS) * QSA_BLOCK_TOKENS;
#pragma unroll
    for (uint t = 0; t < QSA_BLOCK_TOKENS; ++t) {
      if (first + t < causal_end)
        allowed |= 1u << (slot * QSA_BLOCK_TOKENS + t);
    }
  }

  float score[kTokensPerLane];
  if constexpr (Vectorized) {
    threadgroup const vec<Score, 4> *scores4 =
        reinterpret_cast<threadgroup const vec<Score, 4> *>(scores + fused_row * kStepTokens + column);
    threadgroup const float4 *kscales4 =
        reinterpret_cast<threadgroup const float4 *>(key_scales + column);
    float4 low = float4(scores4[0]) * kscales4[0] * score_scale;
    float4 high = float4(scores4[1]) * kscales4[1] * score_scale;
    score[0] = (allowed >> 0) & 1u ? low.x : -INFINITY;
    score[1] = (allowed >> 1) & 1u ? low.y : -INFINITY;
    score[2] = (allowed >> 2) & 1u ? low.z : -INFINITY;
    score[3] = (allowed >> 3) & 1u ? low.w : -INFINITY;
    score[4] = (allowed >> 4) & 1u ? high.x : -INFINITY;
    score[5] = (allowed >> 5) & 1u ? high.y : -INFINITY;
    score[6] = (allowed >> 6) & 1u ? high.z : -INFINITY;
    score[7] = (allowed >> 7) & 1u ? high.w : -INFINITY;
  } else {
#pragma unroll
    for (uint j = 0; j < kTokensPerLane; ++j) {
      const float s = float(scores[fused_row * kStepTokens + column + j]) *
                      key_scales[column + j] * score_scale;
      score[j] = (allowed >> j) & 1u ? s : -INFINITY;
    }
  }

  float local_max = -INFINITY;
#pragma unroll
  for (uint j = 0; j < kTokensPerLane; ++j)
    local_max = max(local_max, score[j]);
  local_max = max(local_max, simd_shuffle_xor(local_max, 1));
  local_max = max(local_max, simd_shuffle_xor(local_max, 2));

  const float previous_max = row_max[fused_row];
  const float next_max = max(previous_max, local_max);

  float probability[kTokensPerLane];
  float local_sum = 0.0f;
#pragma unroll
  for (uint j = 0; j < kTokensPerLane; ++j) {
    probability[j] = (allowed >> j) & 1u ? fast::exp(score[j] - next_max) : 0.0f;
    local_sum += probability[j];
  }
  local_sum += simd_shuffle_xor(local_sum, 1);
  local_sum += simd_shuffle_xor(local_sum, 2);

  if (column == 0u) {
    const float scale = (next_max == -INFINITY || next_max == previous_max)
                            ? 1.0f
                            : fast::exp(previous_max - next_max);
    previous_scale[fused_row] = scale;
    row_sum[fused_row] = row_sum[fused_row] * scale + local_sum;
    row_max[fused_row] = next_max;
    if (scale != 1.0f)
      atomic_store_explicit(rescale, 1u, memory_order_relaxed);
  }

  if constexpr (Vectorized) {
    threadgroup const float4 *vscales4 =
        reinterpret_cast<threadgroup const float4 *>(value_scales + column);
    const float4 low_scales = vscales4[0];
    const float4 high_scales = vscales4[1];
    const float4 low((allowed >> 0) & 1u ? probability[0] * low_scales.x : 0.0f,
                     (allowed >> 1) & 1u ? probability[1] * low_scales.y : 0.0f,
                     (allowed >> 2) & 1u ? probability[2] * low_scales.z : 0.0f,
                     (allowed >> 3) & 1u ? probability[3] * low_scales.w : 0.0f);
    const float4 high((allowed >> 4) & 1u ? probability[4] * high_scales.x : 0.0f,
                      (allowed >> 5) & 1u ? probability[5] * high_scales.y : 0.0f,
                      (allowed >> 6) & 1u ? probability[6] * high_scales.z : 0.0f,
                      (allowed >> 7) & 1u ? probability[7] * high_scales.w : 0.0f);
    threadgroup bfloat4 *probs4 =
        reinterpret_cast<threadgroup bfloat4 *>(probabilities + fused_row * kStepTokens + column);
    probs4[0] = bfloat4(low);
    probs4[1] = bfloat4(high);
  } else {
    threadgroup bfloat *probs = probabilities + fused_row * kStepTokens + column;
#pragma unroll
    for (uint j = 0; j < kTokensPerLane; ++j) {
      probs[j] = bfloat((allowed >> j) & 1u ? probability[j] * value_scales[column + j] : 0.0f);
    }
  }
}

template <uint G, bool Int8Queries, bool Vectorized>
inline void qsa_sparse_attention_impl(device bfloat *all_queries,
                                      device const int8_t *k_pages,
                                      device const int8_t *v_pages,
                                      device const float *k_scales,
                                      device const float *v_scales,
                                      device const uint *page_table,
                                      device const uint *block_lists,
                                      device const uint *list_counts,
                                      device float *partials,
                                      device float *statistics,
                                      constant QsaSparseAttnParams &p,
                                      threadgroup QsaSparseScratch<QSA_ROWS_PER_TILE * G, QSA_HEAD_DIM> &scratch,
                                      uint3 group,
                                      uint tid) {
  constexpr ushort M = QSA_ROWS_PER_TILE * G;
  constexpr ushort N = kStepTokens;
  constexpr ushort D = QSA_HEAD_DIM;
  constexpr uint SoftmaxLanes = uint(M) * kLanesPerRow;
  constexpr bool TwoSoftmaxPasses = SoftmaxLanes > 256u;
  constexpr uint AllRows = (1u << QSA_ROWS_PER_TILE) - 1u;
  static_assert(SoftmaxLanes <= 512u, "at most two softmax passes per threadgroup");

  const uint kv_head = group.x % QSA_KV_HEADS;
  const uint split = group.x / QSA_KV_HEADS;
  const uint tile = group.y;
  if (tile >= p.num_tiles || kv_head >= QSA_KV_HEADS || split >= p.splits)
    return;

  const uint tile_first_row = tile * QSA_ROWS_PER_TILE;
  const uint active_rows = min(QSA_ROWS_PER_TILE, p.total_rows - tile_first_row);
  const uint first_position = p.first_position + tile_first_row;
  const uint history = qsa_history_blocks(first_position, active_rows);
  const uint count = p.has_block_lists ? list_counts[tile] : history;
  if (count == 0u)
    return;

  const uint per_split = qsa_split_entries(count, p.splits);
  const uint begin = split * per_split;
  if (begin >= count)
    return;
  const uint end = min(count, begin + per_split);

  const ulong tile_head = ulong(tile) * QSA_KV_HEADS + kv_head;
  const ulong slot = tile_head * p.splits + split;
  device bfloat *tile_queries = all_queries + tile_head * M * D;
  device const uint *list = p.has_block_lists ? (block_lists + ulong(tile) * p.max_list_entries) : nullptr;

  using QueryElement = conditional_t<Int8Queries, int8_t, bfloat>;
  using Score = conditional_t<Int8Queries, int, float>;

  const float inv_sqrt_d = rsqrt(float(D));
  float score_scale0 = inv_sqrt_d;
  float score_scale1 = inv_sqrt_d;
  device QueryElement *queries;

  if constexpr (Int8Queries) {
    queries = reinterpret_cast<device int8_t *>(partials + slot * M * D);
    score_scale0 *= qsa_quantize_query_row_lanes<M, D>(tile_queries, queries, tid);
    if constexpr (TwoSoftmaxPasses)
      score_scale1 *= qsa_quantize_query_row_lanes<M, D>(tile_queries, queries, tid + 256u);
  } else {
    queries = tile_queries;
  }

  if (tid < M) {
    scratch.row_max[tid] = -INFINITY;
    scratch.row_sum[tid] = 0.0f;
  }

  threadgroup Score *step_score_tile = reinterpret_cast<threadgroup Score *>(scratch.scores);
  auto qt = tensor(queries, dextents<int, 2>{D, M}, array<int, 2>{1, D});
  auto st = tensor(step_score_tile, dextents<int, 2>{N, M}, array<int, 2>{1, N});
  auto pt = tensor(scratch.probabilities, dextents<int, 2>{N, M}, array<int, 2>{1, N});
  tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline> kv_stage(
      scratch.stage, dextents<int, 2>{D, N}, array<int, 2>{1, D});

  auto q0 = qt.template slice<D, M>(0, 0);
  auto p0 = pt.template slice<N, M>(0, 0);
  auto stage0 = kv_stage.template slice<D, N>(0, 0);

  constexpr auto qk_desc =
      matmul2d_descriptor(M, N, D, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto pv_desc =
      matmul2d_descriptor(M, D, N, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<qk_desc, execution_simdgroups<8>> qk;
  matmul2d<pv_desc, execution_simdgroups<8>> pv;

  auto running = pv.template get_destination_cooperative_tensor<decltype(p0), decltype(stage0), float>();
  const bool running_full = uint(running.get_capacity()) * 256u == uint(M) * D;
#pragma unroll
  for (ushort i = 0; i < running.get_capacity(); ++i) {
    if (running_full || running.is_valid_element(i))
      running[i] = 0.0f;
  }

  constexpr ulong ScalePageStride = ulong(QSA_KV_HEADS) * QSA_PAGE_TOKENS;
  const ulong scale_head_offset = ulong(kv_head) * QSA_PAGE_TOKENS;

  auto load_step_meta = [&](uint step_base) {
    if (tid < kStepBlocks) {
      const uint idx = step_base + tid;
      uint entry = QSA_NO_ENTRY;
      if (idx < end)
        entry = list ? list[idx] : ((idx << QSA_BLOCK_ROW_BITS) | AllRows);
      if ((entry >> QSA_BLOCK_ROW_BITS) >= history)
        entry = QSA_NO_ENTRY;
      scratch.entries[tid] = entry;
      scratch.pages[tid] = (entry == QSA_NO_ENTRY)
                               ? 0u
                               : page_table[(entry >> QSA_BLOCK_ROW_BITS) / QSA_PAGE_BLOCKS];
    }
  };

  // Pre-load step 0 metadata and fold the one-time INT8 query `mem_device`
  // visibility fence into this single pre-loop barrier (zero per-step branch).
  load_step_meta(begin);
  if (tid == 0u)
    atomic_store_explicit(&scratch.rescale, 0u, memory_order_relaxed);
  threadgroup_barrier(Int8Queries ? (mem_flags::mem_threadgroup | mem_flags::mem_device)
                                  : mem_flags::mem_threadgroup);

  for (uint step = begin; step < end; step += kStepBlocks) {
    qsa_gather_kv_stage<D>(scratch.stage, scratch.entries, scratch.pages, k_pages, kv_head, tid);
    if (tid < N) {
      const uint slot_idx = tid / QSA_BLOCK_TOKENS;
      const uint entry = scratch.entries[slot_idx];
      float ks = 0.0f, vs = 0.0f;
      if (entry != QSA_NO_ENTRY) {
        const uint block = entry >> QSA_BLOCK_ROW_BITS;
        const uint page_tok = (block % QSA_PAGE_BLOCKS) * QSA_BLOCK_TOKENS + (tid % QSA_BLOCK_TOKENS);
        const ulong sbase = ulong(scratch.pages[slot_idx]) * ScalePageStride + scale_head_offset + page_tok;
        ks = k_scales[sbase];
        vs = v_scales[sbase];
      }
      scratch.key_scales[tid] = ks;
      scratch.value_scales[tid] = vs;
    }
    if (tid == 0u)
      atomic_store_explicit(&scratch.rescale, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto step_scores = qk.template get_destination_cooperative_tensor<decltype(q0), decltype(stage0), Score>();
    qk.run(q0, stage0, step_scores);
    step_scores.store(st.template slice<N, M>(0, 0));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Stage values into the shared buffer while softmax reads only scores and scales.
    qsa_gather_kv_stage<D>(scratch.stage, scratch.entries, scratch.pages, v_pages, kv_head, tid);

    if constexpr (!TwoSoftmaxPasses) {
      if (tid < SoftmaxLanes) {
        qsa_sparse_softmax_lane<G, Vectorized, Score>(
            step_score_tile, scratch.probabilities, scratch.row_max, scratch.row_sum,
            scratch.previous_scale, &scratch.rescale, scratch.key_scales, scratch.value_scales,
            scratch.entries, score_scale0, first_position, active_rows, tid);
      }
    } else {
      // Deliberately NOT unrolled: unrolling doubles register pressure on M5 (M=96)
      // and regresses prefill by ~12%.
      for (uint lane = tid; lane < SoftmaxLanes; lane += 256u) {
        const float sscale = (lane < 256u) ? score_scale0 : score_scale1;
        qsa_sparse_softmax_lane<G, Vectorized, Score>(
            step_score_tile, scratch.probabilities, scratch.row_max, scratch.row_sum,
            scratch.previous_scale, &scratch.rescale, scratch.key_scales, scratch.value_scales,
            scratch.entries, sscale, first_position, active_rows, lane);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Overlap next step's metadata load alongside rescale + PV.
    const bool has_next = step + kStepBlocks < end;
    if (has_next)
      load_step_meta(step + kStepBlocks);

    if (atomic_load_explicit(&scratch.rescale, memory_order_relaxed)) {
#pragma unroll
      for (ushort i = 0; i < running.get_capacity(); ++i) {
        if (!running_full && !running.is_valid_element(i))
          continue;
        auto coords = running.get_multidimensional_index(i);
        running[i] *= scratch.previous_scale[coords[1]];
      }
    }

    pv.run(p0, stage0, running);
    if (has_next)
      threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  auto target = tensor(partials + slot * M * D, dextents<int, 2>{D, M}, array<int, 2>{1, D});
  running.store(target.template slice<D, M>(0, 0));
  if (tid < M) {
    statistics[(slot * M + tid) * 2u + 0u] = scratch.row_max[tid];
    statistics[(slot * M + tid) * 2u + 1u] = scratch.row_sum[tid];
  }
}

template <uint G>
inline void qsa_sparse_reduce_impl(device const float *partials,
                                   device const float *statistics,
                                   device const uint *list_counts,
                                   device bfloat *output,
                                   constant QsaSparseReduceParams &p,
                                   uint3 group,
                                   uint tid) {
  constexpr uint M = QSA_ROWS_PER_TILE * G;
  constexpr uint D = QSA_HEAD_DIM;
  const uint fused_row = group.x;
  const uint tile = group.y;
  const uint kv_head = group.z;
  if (fused_row >= M || tile >= p.num_tiles || kv_head >= QSA_KV_HEADS || tid >= D)
    return;

  const uint tile_first_row = tile * QSA_ROWS_PER_TILE;
  const uint active_rows = min(QSA_ROWS_PER_TILE, p.total_rows - tile_first_row);
  const uint first_position = p.first_position + tile_first_row;
  const uint count = p.has_block_lists ? list_counts[tile]
                                       : qsa_history_blocks(first_position, active_rows);
  const ulong tile_head = ulong(tile) * QSA_KV_HEADS + kv_head;
  device bfloat *out_row = output + (tile_head * M + fused_row) * D;

  if (count == 0u) {
    out_row[tid] = bfloat(0.0f);
    return;
  }

  const uint written = qsa_written_splits(count, p.splits);
  float global_max = -INFINITY;
  bool any_nan = false;
  for (uint s = 0; s < written; ++s) {
    const ulong slot = tile_head * p.splits + s;
    const float m = statistics[(slot * M + fused_row) * 2u + 0u];
    const float l = statistics[(slot * M + fused_row) * 2u + 1u];
    if (isnan(m) || isnan(l))
      any_nan = true;
    global_max = max(global_max, m);
  }
  if (any_nan) {
    out_row[tid] = bfloat(NAN);
    return;
  }
  if (global_max == -INFINITY) {
    out_row[tid] = bfloat(0.0f);
    return;
  }

  float total_sum = 0.0f;
  float acc = 0.0f;
  for (uint s = 0; s < written; ++s) {
    const ulong slot = tile_head * p.splits + s;
    const float m = statistics[(slot * M + fused_row) * 2u + 0u];
    const float l = statistics[(slot * M + fused_row) * 2u + 1u];
    if (m == -INFINITY || l == 0.0f)
      continue;
    const float w = fast::exp(m - global_max);
    total_sum += l * w;
    acc += partials[(slot * M + fused_row) * D + tid] * w;
  }

  out_row[tid] = bfloat(total_sum > 0.0f ? (acc / total_sum) : 0.0f);
}

}  // namespace

#define QSA_SPARSE_ATTN_KERNEL(Name, G, Int8Q, Vec)                                          \
  kernel void Name(device bfloat *queries [[buffer(0)]],                                     \
                   device const int8_t *k_pages [[buffer(1)]],                               \
                   device const int8_t *v_pages [[buffer(2)]],                               \
                   device const float *k_scales [[buffer(3)]],                               \
                   device const float *v_scales [[buffer(4)]],                               \
                   device const uint *page_table [[buffer(5)]],                              \
                   device const uint *block_lists [[buffer(6)]],                             \
                   device const uint *list_counts [[buffer(7)]],                             \
                   device float *partials [[buffer(8)]],                                     \
                   device float *statistics [[buffer(9)]],                                   \
                   constant QsaSparseAttnParams &p [[buffer(10)]],                           \
                   uint3 group [[threadgroup_position_in_grid]],                             \
                   uint tid [[thread_index_in_threadgroup]]) {                               \
    threadgroup QsaSparseScratch<QSA_ROWS_PER_TILE * (G), QSA_HEAD_DIM> scratch;             \
    qsa_sparse_attention_impl<G, Int8Q, Vec>(queries, k_pages, v_pages, k_scales, v_scales,  \
                                             page_table, block_lists, list_counts, partials, \
                                             statistics, p, scratch, group, tid);            \
  }

// Qwen4-35B-A3B (16Q / 2KV, GQA-8, M=64)
QSA_SPARSE_ATTN_KERNEL(qsa_sparse_attn_q8_scalar_g8, 8u, false, false)
QSA_SPARSE_ATTN_KERNEL(qsa_sparse_attn_q8_vec_g8,    8u, false, true)
QSA_SPARSE_ATTN_KERNEL(qsa_sparse_attn_q8q_g8,       8u, true,  true)

// Qwen3.8-Flash-Next (24Q / 2KV, GQA-12, M=96)
QSA_SPARSE_ATTN_KERNEL(qsa_sparse_attn_q8_scalar_g12, 12u, false, false)
QSA_SPARSE_ATTN_KERNEL(qsa_sparse_attn_q8_vec_g12,    12u, false, true)
QSA_SPARSE_ATTN_KERNEL(qsa_sparse_attn_q8q_g12,       12u, true,  true)

#undef QSA_SPARSE_ATTN_KERNEL

kernel void qsa_sparse_reduce_g8(device const float *partials [[buffer(0)]],
                                 device const float *statistics [[buffer(1)]],
                                 device const uint *list_counts [[buffer(2)]],
                                 device bfloat *output [[buffer(3)]],
                                 constant QsaSparseReduceParams &p [[buffer(4)]],
                                 uint3 group [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
  qsa_sparse_reduce_impl<8u>(partials, statistics, list_counts, output, p, group, tid);
}

kernel void qsa_sparse_reduce_g12(device const float *partials [[buffer(0)]],
                                  device const float *statistics [[buffer(1)]],
                                  device const uint *list_counts [[buffer(2)]],
                                  device bfloat *output [[buffer(3)]],
                                  constant QsaSparseReduceParams &p [[buffer(4)]],
                                  uint3 group [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]]) {
  qsa_sparse_reduce_impl<12u>(partials, statistics, list_counts, output, p, group, tid);
}
