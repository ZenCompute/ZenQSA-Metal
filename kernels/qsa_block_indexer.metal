// ZenQSA-Metal — Standalone Metal 4 MPP QSA Block Indexer & 2-Pass Ballot Select
// Copyright (c) 2026 ZenCompute Contributors
// Licensed under the Apache License, Version 2.0.
//
// Implements both baseline and optimized Qwen4 QSA Block Indexer kernels:
//   - Score (baseline):  8-row staged-Q, 1 tile/TG, scalar ReLU-sum
//   - Score (optimized): 64-row (2 x M=128) shared-key tiled prefill reading direct
//                        device `q` (8x less key DRAM traffic, 24 KiB TGEM), block
//                        loop with uniform per-simdgroup page lookup, float4 ReLU-sum,
//                        plus union-aliased verify8 (16 KiB) / verify16 (24 KiB) kernels.
//   - Select (baseline): 11-bit (2048-bin) multi-pass radix select + separate bitmap pass
//   - Select (optimized): 12-bit (4096-bin) Pass 1 + fused Pass 2 (`simd_ballot`
//                        bitmap emission + TGEM bin0 candidate gather <= 1920),
//                        finishing in TGEM via zero-loop 1-bin/thread 8-bit sub-passes
//                        with 100% bit-exact tie-breaking fallback.
//   - Block-list builder: compacts 8 rows' bitmaps per tile into `(block << 8) | row_mask`.

#include "qsa_types.h"

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>

using namespace metal;
using namespace mpp::tensor_ops;

namespace {

constant constexpr uint kDim = QSA_INDEXER_DIM;
constant constexpr uint kHeads = QSA_INDEXER_HEADS;
constant constexpr uint kBlock = QSA_BLOCK_TOKENS;
constant constexpr uint kPageBlocks = QSA_PAGE_BLOCKS;
constant constexpr uint kScoreBlocks = QSA_SCORE_BLOCKS;
constant constexpr uint kScoreThreads = QSA_SCORE_THREADS;
constant constexpr uint kPrefillRows = QSA_PREFILL_ROWS;
constant constexpr uint kPrefillHalfRows = QSA_PREFILL_ROWS / 2u;
constant constexpr uint kSmallRows = QSA_SMALL_ROWS;
constant constexpr uint kVerifyRows = QSA_VERIFY_ROWS;
constant constexpr uint kChunks = kDim * sizeof(bfloat) / sizeof(uint4);  // 16 uint4 per key/head

static_assert((kScoreBlocks * kChunks) % kScoreThreads == 0u, "whole 16-byte key chunks per thread");
static_assert(kScoreBlocks % kPageBlocks == 0u, "a score step spans whole KV pages");
static_assert((kPageBlocks * kChunks) % 32u == 0u, "each simdgroup reads one page per chunk pass");
static_assert(kPrefillHalfRows * 2u == kPrefillRows, "prefill tile runs two 32-row halves");

// 24 KiB TGEM: 32 staged keys (8 KiB) + 32x4x32 float products (16 KiB).
struct QsaPrefillScoreTile {
  alignas(16) bfloat k[kScoreBlocks * kDim];
  alignas(16) float products[kPrefillHalfRows * kHeads * kScoreBlocks];
};

// Staged-Q scratch: 16 KiB for 8 rows (2 TG/core), 24 KiB for 16 rows.
// `products` aliases `k` once the MPP dot product finishes reading `k`.
template <uint Rows>
struct QsaStagedScoreTile {
  alignas(16) bfloat q[Rows * kHeads * kDim];
  union {
    alignas(16) bfloat k[kScoreBlocks * kDim];
    alignas(16) float products[Rows * kHeads * kScoreBlocks];
  };
};

template <uint Rows>
inline void qsa_load_queries_staged(threadgroup bfloat *dst,
                                    device const bfloat *queries,
                                    uint active_rows,
                                    uint tid) {
  device const uint4 *src = reinterpret_cast<device const uint4 *>(queries);
  for (uint c = tid; c < Rows * kHeads * kChunks; c += kScoreThreads) {
    reinterpret_cast<threadgroup uint4 *>(dst)[c] =
        (c / (kHeads * kChunks) < active_rows) ? src[c] : uint4(0);
  }
}

// Loads 32 pooled block keys from paged index storage into `tile_k`.
// Each 8-block page spans 128 uint4 chunks (4 full simdgroups), so every
// simdgroup resolves a single uniform page-table entry with zero extra barrier.
inline void qsa_load_index_keys(threadgroup bfloat *tile_k,
                                device const bfloat *index_pages,
                                device const uint *page_table,
                                uint block0,
                                uint blocks_limit,
                                uint tid) {
  constexpr ulong PageElems = ulong(kPageBlocks) * kDim;
#pragma unroll
  for (uint c = tid; c < kScoreBlocks * kChunks; c += kScoreThreads) {
    const uint b_local = c / kChunks;
    const uint page_block = block0 + (b_local / kPageBlocks) * kPageBlocks;
    uint4 data = uint4(0);
    if (page_block < blocks_limit) {
      const uint phys_page = page_table[page_block / kPageBlocks];
      if (block0 + b_local < blocks_limit) {
        device const bfloat *key = index_pages + ulong(phys_page) * PageElems +
                                   ulong(b_local % kPageBlocks) * kDim;
        data = reinterpret_cast<device const uint4 *>(key)[c % kChunks];
      }
    }
    reinterpret_cast<threadgroup uint4 *>(tile_k)[c] = data;
  }
}

template <uint Rows, bool Aliased, typename QTensor>
inline void qsa_score_tile_matmul(QTensor qt,
                                  threadgroup bfloat *tile_k,
                                  threadgroup float *products) {
  constexpr ushort M = Rows * kHeads;
  constexpr ushort N = kScoreBlocks;
  constexpr ushort D = kDim;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  auto kt = tensor(tile_k, dextents<int, 2>{D, N}, array<int, 2>{1, D});
  auto pt = tensor(products, dextents<int, 2>{N, M}, array<int, 2>{1, N});
  auto q0 = qt.template slice<D, M>(0, 0);
  auto k0 = kt.template slice<D, N>(0, 0);

  constexpr auto desc =
      matmul2d_descriptor(M, N, D, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<kScoreThreads / 32u>> matmul;
  auto dots = matmul.template get_destination_cooperative_tensor<decltype(q0), decltype(k0), float>();
  matmul.run(q0, k0, dots);
  if constexpr (Aliased)
    threadgroup_barrier(mem_flags::mem_threadgroup);
  dots.store(pt.template slice<N, M>(0, 0));
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Vectorized float4 ReLU-sum reduction over the 4 indexer heads.
template <uint Rows>
inline void qsa_store_scores_vec4(threadgroup const float *products,
                                  device float *scores,
                                  uint row_offset,
                                  uint active_rows,
                                  uint score_stride,
                                  uint block0,
                                  uint limit,
                                  uint tid) {
  constexpr uint GroupsPerRow = kScoreBlocks / 4u;
  constexpr uint TotalGroups = Rows * GroupsPerRow;
  static_assert(TotalGroups <= kScoreThreads, "at most one float4 score group per thread");
  if (tid >= TotalGroups)
    return;

  const uint r = tid / GroupsPerRow;
  const uint g = tid % GroupsPerRow;
  const uint b = g * 4u;
  if (r >= active_rows || block0 + b >= limit)
    return;

  threadgroup const float4 *p4 = reinterpret_cast<threadgroup const float4 *>(products);
  float4 acc = max(p4[(r * kHeads + 0u) * GroupsPerRow + g], 0.0f) +
               max(p4[(r * kHeads + 1u) * GroupsPerRow + g], 0.0f) +
               max(p4[(r * kHeads + 2u) * GroupsPerRow + g], 0.0f) +
               max(p4[(r * kHeads + 3u) * GroupsPerRow + g], 0.0f);
  acc /= sqrt(float(kDim));

  device float *dst = scores + ulong(row_offset + r) * score_stride + block0 + b;
  if ((score_stride & 3u) == 0u && block0 + b + 4u <= limit) {
    *reinterpret_cast<device float4 *>(dst) = acc;
  } else {
    dst[0] = acc.x;
    if (block0 + b + 1u < limit) dst[1] = acc.y;
    if (block0 + b + 2u < limit) dst[2] = acc.z;
    if (block0 + b + 3u < limit) dst[3] = acc.w;
  }
}

template <uint TileRows>
inline void qsa_score_verify_body(device bfloat *queries,
                                  device const bfloat *index_pages,
                                  device const uint *page_table,
                                  device float *scores,
                                  constant QsaIndexerScoreParams &p,
                                  uint2 group,
                                  uint2 groups,
                                  uint tid,
                                  threadgroup QsaStagedScoreTile<TileRows> &tile) {
  const uint row0 = group.y * TileRows;
  if (row0 >= p.rows)
    return;
  const uint last = min(p.rows, row0 + TileRows);
  const uint active = last - row0;
  const uint complete = p.history_blocks ? p.history_blocks
                                         : (p.first_position + p.row_offset + last) / kBlock;
  if (complete <= p.top_blocks)
    return;

  const uint block_tiles = (complete + kScoreBlocks - 1u) / kScoreBlocks;
  const uint steps = (block_tiles + groups.x - 1u) / groups.x;
  const uint step_begin = group.x * steps;
  if (step_begin >= block_tiles)
    return;
  const uint step_end = min(block_tiles, step_begin + steps);

  device bfloat *q_ptr = queries + (ulong(p.row_offset) + row0) * kHeads * kDim;
  if (active == TileRows) {
    auto qt = tensor(q_ptr, dextents<int, 2>{kDim, TileRows * kHeads}, array<int, 2>{1, kDim});
    for (uint s = step_begin; s < step_end; ++s) {
      const uint block0 = s * kScoreBlocks;
      qsa_load_index_keys(tile.k, index_pages, page_table, block0, complete, tid);
      qsa_score_tile_matmul<TileRows, true>(qt, tile.k, tile.products);
      qsa_store_scores_vec4<TileRows>(tile.products, scores, row0, active, p.score_stride,
                                      block0, complete, tid);
      if (s + 1u < step_end)
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  } else {
    qsa_load_queries_staged<TileRows>(tile.q, q_ptr, active, tid);
    auto qt = tensor(tile.q, dextents<int, 2>{kDim, TileRows * kHeads}, array<int, 2>{1, kDim});
    for (uint s = step_begin; s < step_end; ++s) {
      const uint block0 = s * kScoreBlocks;
      qsa_load_index_keys(tile.k, index_pages, page_table, block0, complete, tid);
      qsa_score_tile_matmul<TileRows, true>(qt, tile.k, tile.products);
      qsa_store_scores_vec4<TileRows>(tile.products, scores, row0, active, p.score_stride,
                                      block0, complete, tid);
      if (s + 1u < step_end)
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

// ============================================================================
// Radix Select Helpers (Baseline 11-bit 4-pass vs Optimized 12-bit 2-pass)
// ============================================================================

constant constexpr uint kSelectThreads = QSA_SELECT_THREADS;

template <uint SelectBits, uint MaxCandidates>
struct QsaSelectScratch {
  atomic_uint histogram[1u << SelectBits];
  uint candidates[MaxCandidates];
  uint candidate_blocks[MaxCandidates];
  atomic_uint candidate_count;
  uint simd_counts[kSelectThreads / 32u];
  uint threshold[3];
};

template <uint SelectBits, uint MaxCandidates, uint StepBits = SelectBits>
inline void qsa_radix_threshold(threadgroup QsaSelectScratch<SelectBits, MaxCandidates> &x,
                                uint bins,
                                uint wanted,
                                uint tid,
                                uint lane,
                                uint sg) {
  constexpr uint kRun = (1u << StepBits) / kSelectThreads;
  static_assert((1u << StepBits) % kSelectThreads == 0u, "bins divide evenly across threads");

  uint run[kRun];
  uint local = 0u;
  for (uint j = 0; j < kRun; ++j) {
    const uint below = tid * kRun + j;
    run[j] = (below < bins)
                 ? atomic_load_explicit(&x.histogram[bins - 1u - below], memory_order_relaxed)
                 : 0u;
    local += run[j];
  }
  const uint inclusive = simd_prefix_inclusive_sum(local);
  if (lane == 31u)
    x.simd_counts[sg] = inclusive;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint above = inclusive - local;
  for (uint g = 0; g < sg; ++g)
    above += x.simd_counts[g];

  if (above < wanted && above + local >= wanted) {
    for (uint j = 0; j < kRun; ++j) {
      if (above + run[j] >= wanted) {
        x.threshold[0] = bins - 1u - (tid * kRun + j);
        x.threshold[1] = wanted - above;
        x.threshold[2] = uint(run[j] == wanted - above);
        break;
      }
      above += run[j];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Fast 256-thread threshold over <= 256 bins (1 bin/thread, zero loop).
inline void qsa_fast_threshold(threadgroup atomic_uint *hist,
                               threadgroup uint *simd_counts,
                               threadgroup uint *out,
                               uint bins,
                               uint wanted,
                               uint tid,
                               uint lane,
                               uint sg) {
  const uint cnt = (tid < bins)
                       ? atomic_load_explicit(&hist[bins - 1u - tid], memory_order_relaxed)
                       : 0u;
  const uint inclusive = simd_prefix_inclusive_sum(cnt);
  if (lane == 31u)
    simd_counts[sg] = inclusive;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint above = inclusive - cnt;
  for (uint g = 0; g < sg; ++g)
    above += simd_counts[g];
  if (above < wanted && above + cnt >= wanted) {
    out[0] = bins - 1u - tid;
    out[1] = wanted - above;
    out[2] = uint(cnt == wanted - above);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <uint SelectBits, uint MaxCandidates>
inline void qsa_emit_bitmap_fallback(device const float *s,
                                     uint complete,
                                     uint words,
                                     device uint *bits,
                                     uint prefix,
                                     uint prefix_mask,
                                     uint wanted,
                                     bool all,
                                     threadgroup QsaSelectScratch<SelectBits, MaxCandidates> &x,
                                     uint lane,
                                     uint sg) {
  constexpr uint kSimdgroups = kSelectThreads / 32u;
  const uint per = (words + kSimdgroups - 1u) / kSimdgroups;
  const uint w0 = min(sg * per, words);
  const uint w1 = min(w0 + per, words);
  uint before = 0u;

  if (!all) {
    uint equal = 0u;
    for (uint w = w0; w < w1; ++w) {
      const uint b = w * 32u + lane;
      equal += (b < complete && (as_type<uint>(s[b]) & prefix_mask) == prefix) ? 1u : 0u;
    }
    equal = simd_sum(equal);
    if (lane == 0u)
      x.simd_counts[sg] = equal;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint g = 0; g < sg; ++g)
      before += x.simd_counts[g];
  }

  for (uint w = w0; w < w1; ++w) {
    const uint b = w * 32u + lane;
    const uint v = (b < complete) ? (as_type<uint>(s[b]) & prefix_mask) : 0u;
    const bool equal = (b < complete) && (v == prefix);
    const uint equals = uint(static_cast<simd_vote::vote_t>(simd_ballot(equal)));
    const bool take = (b < complete && v > prefix) ||
                      (equal && (all || before + popcount(equals & ((1u << lane) - 1u)) < wanted));
    uint word = uint(static_cast<simd_vote::vote_t>(simd_ballot(take)));
    if (w == complete / 32u)
      word |= 1u << (complete % 32u);
    if (lane == 0u)
      bits[w] = word;
    before += popcount(equals);
  }
}

}  // namespace

// ============================================================================
// Baseline Score Kernel: 8 rows x 32 blocks per threadgroup, staged Q, no loop
// ============================================================================
kernel void qsa_indexer_score_naive(device bfloat *queries [[buffer(0)]],
                                    device const bfloat *index_pages [[buffer(1)]],
                                    device const uint *page_table [[buffer(2)]],
                                    device float *scores [[buffer(3)]],
                                    constant QsaIndexerScoreParams &p [[buffer(4)]],
                                    uint2 group [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup QsaStagedScoreTile<kSmallRows> tile;
  const uint row0 = group.y * kSmallRows;
  if (row0 >= p.rows)
    return;
  const uint last = min(p.rows, row0 + kSmallRows);
  const uint active = last - row0;
  const uint complete = p.history_blocks ? p.history_blocks
                                         : (p.first_position + p.row_offset + last) / kBlock;
  if (complete <= p.top_blocks)
    return;

  const uint block0 = group.x * kScoreBlocks;
  if (block0 >= complete)
    return;

  qsa_load_queries_staged<kSmallRows>(tile.q, queries + (ulong(p.row_offset) + row0) * kHeads * kDim,
                                      active, tid);
  constexpr ulong PageElems = ulong(kPageBlocks) * kDim;
  for (uint c = tid; c < kScoreBlocks * kChunks; c += kScoreThreads) {
    const uint b = block0 + c / kChunks;
    uint4 data = uint4(0);
    if (b < complete) {
      const uint phys_page = page_table[b / kPageBlocks];
      device const bfloat *key = index_pages + ulong(phys_page) * PageElems +
                                 ulong(b % kPageBlocks) * kDim;
      data = reinterpret_cast<device const uint4 *>(key)[c % kChunks];
    }
    reinterpret_cast<threadgroup uint4 *>(tile.k)[c] = data;
  }

  auto qt = tensor(tile.q, dextents<int, 2>{kDim, kSmallRows * kHeads}, array<int, 2>{1, kDim});
  qsa_score_tile_matmul<kSmallRows, true>(qt, tile.k, tile.products);

  // Scalar ReLU-sum (1 score per thread for 8 x 32 = 256 scores).
  const uint r = tid / kScoreBlocks;
  const uint b = tid % kScoreBlocks;
  if (r < active && block0 + b < complete) {
    float sum = 0.0f;
#pragma unroll
    for (uint h = 0; h < kHeads; ++h)
      sum += max(tile.products[(r * kHeads + h) * kScoreBlocks + b], 0.0f);
    scores[ulong(row0 + r) * p.score_stride + block0 + b] = sum / sqrt(float(kDim));
  }
}

// ============================================================================
// Optimized Prefill Score: 64 rows (2 x 32-row passes sharing staged keys),
// direct device Q, block loop, uniform page lookup, float4 ReLU-sum
// ============================================================================
kernel void qsa_indexer_score_tiled64(device bfloat *queries [[buffer(0)]],
                                      device const bfloat *index_pages [[buffer(1)]],
                                      device const uint *page_table [[buffer(2)]],
                                      device float *scores [[buffer(3)]],
                                      constant QsaIndexerScoreParams &p [[buffer(4)]],
                                      uint2 group [[threadgroup_position_in_grid]],
                                      uint2 groups [[threadgroups_per_grid]],
                                      uint tid [[thread_index_in_threadgroup]]) {
  threadgroup QsaPrefillScoreTile tile;
  const uint row0 = group.y * kPrefillRows;
  if (row0 + kPrefillRows > p.rows)
    return;
  const uint complete = p.history_blocks ? p.history_blocks
                                         : (p.first_position + p.row_offset + row0 + kPrefillRows) / kBlock;
  if (complete <= p.top_blocks)
    return;

  const uint block_tiles = (complete + kScoreBlocks - 1u) / kScoreBlocks;
  const uint steps = (block_tiles + groups.x - 1u) / groups.x;
  const uint step_begin = group.x * steps;
  if (step_begin >= block_tiles)
    return;
  const uint step_end = min(block_tiles, step_begin + steps);

  device bfloat *q0_ptr = queries + (ulong(p.row_offset) + row0) * kHeads * kDim;
  device bfloat *q1_ptr = q0_ptr + ulong(kPrefillHalfRows) * kHeads * kDim;
  auto qt0 = tensor(q0_ptr, dextents<int, 2>{kDim, kPrefillHalfRows * kHeads}, array<int, 2>{1, kDim});
  auto qt1 = tensor(q1_ptr, dextents<int, 2>{kDim, kPrefillHalfRows * kHeads}, array<int, 2>{1, kDim});

  for (uint s = step_begin; s < step_end; ++s) {
    const uint block0 = s * kScoreBlocks;
    qsa_load_index_keys(tile.k, index_pages, page_table, block0, complete, tid);
    qsa_score_tile_matmul<kPrefillHalfRows, false>(qt0, tile.k, tile.products);
    qsa_store_scores_vec4<kPrefillHalfRows>(tile.products, scores, row0, kPrefillHalfRows,
                                            p.score_stride, block0, complete, tid);
    qsa_score_tile_matmul<kPrefillHalfRows, false>(qt1, tile.k, tile.products);
    qsa_store_scores_vec4<kPrefillHalfRows>(tile.products, scores, row0 + kPrefillHalfRows,
                                            kPrefillHalfRows, p.score_stride, block0, complete, tid);
    if (s + 1u < step_end)
      threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Optimized 8-row tail / verify8 and 16-row verify16 score kernels (separate
// pipelines so each compiles a single matmul2d geometry without register bloat).
kernel void qsa_indexer_score_verify8(device bfloat *queries [[buffer(0)]],
                                      device const bfloat *index_pages [[buffer(1)]],
                                      device const uint *page_table [[buffer(2)]],
                                      device float *scores [[buffer(3)]],
                                      constant QsaIndexerScoreParams &p [[buffer(4)]],
                                      uint2 group [[threadgroup_position_in_grid]],
                                      uint2 groups [[threadgroups_per_grid]],
                                      uint tid [[thread_index_in_threadgroup]]) {
  threadgroup QsaStagedScoreTile<kSmallRows> tile;
  qsa_score_verify_body<kSmallRows>(queries, index_pages, page_table, scores, p, group, groups, tid, tile);
}

kernel void qsa_indexer_score_verify16(device bfloat *queries [[buffer(0)]],
                                       device const bfloat *index_pages [[buffer(1)]],
                                       device const uint *page_table [[buffer(2)]],
                                       device float *scores [[buffer(3)]],
                                       constant QsaIndexerScoreParams &p [[buffer(4)]],
                                       uint2 group [[threadgroup_position_in_grid]],
                                       uint2 groups [[threadgroups_per_grid]],
                                       uint tid [[thread_index_in_threadgroup]]) {
  threadgroup QsaStagedScoreTile<kVerifyRows> tile;
  qsa_score_verify_body<kVerifyRows>(queries, index_pages, page_table, scores, p, group, groups, tid, tile);
}

// ============================================================================
// Baseline Select Kernel: 11-bit (2048-bin) multi-pass radix select + separate
// DRAM bitmap emission pass (3-4 DRAM passes over `scores`)
// ============================================================================
kernel void qsa_indexer_select_naive(device const float *scores [[buffer(0)]],
                                     device uint *bitmaps [[buffer(1)]],
                                     constant QsaIndexerSelectParams &p [[buffer(2)]],
                                     uint row [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint kBits = 11u;
  constexpr uint kMaxCand = 2048u;
  threadgroup QsaSelectScratch<kBits, kMaxCand> x;

  if (row >= p.rows)
    return;
  const uint complete = p.history_blocks ? p.history_blocks
                                         : (p.first_position + p.row_offset + row + 1u) / kBlock;
  const uint words = min(p.mask_words, (complete + QSA_TILE_SLACK) / 32u + 1u);
  device const float *s = scores + ulong(row) * p.score_stride;
  device uint *bits = bitmaps + (ulong(p.row_offset) + row) * p.mask_words;

  if (complete <= p.top_blocks) {
    for (uint w = tid; w < words; w += kSelectThreads) {
      const uint first = w * 32u;
      const uint end = complete + 1u;
      bits[w] = (first >= end) ? 0u : ((end - first >= 32u) ? ~0u : ((1u << (end - first)) - 1u));
    }
    return;
  }

  uint prefix = 0u, prefix_mask = 0u, wanted = p.top_blocks;
  bool all = false, gathered = false;
  uint cand_count = 0u;

  for (int high = 30; high >= 0 && !all; high -= int(kBits)) {
    const uint width = min(kBits, uint(high) + 1u);
    const uint shift = uint(high) + 1u - width;
    const uint bins = 1u << width;

    for (uint i = tid; i < bins; i += kSelectThreads)
      atomic_store_explicit(&x.histogram[i], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (gathered) {
      for (uint i = tid; i < cand_count; i += kSelectThreads) {
        const uint v = x.candidates[i];
        if ((v & prefix_mask) == prefix)
          atomic_fetch_add_explicit(&x.histogram[(v >> shift) & (bins - 1u)], 1u, memory_order_relaxed);
      }
    } else {
      for (uint b = tid; b < complete; b += kSelectThreads) {
        const uint v = as_type<uint>(s[b]);
        if ((v & prefix_mask) == prefix)
          atomic_fetch_add_explicit(&x.histogram[(v >> shift) & (bins - 1u)], 1u, memory_order_relaxed);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    qsa_radix_threshold<kBits, kMaxCand>(x, bins, wanted, tid, lane, sg);
    prefix |= x.threshold[0] << shift;
    prefix_mask |= (bins - 1u) << shift;
    wanted = x.threshold[1];
    all = x.threshold[2] != 0u;

    if (!all && !gathered &&
        atomic_load_explicit(&x.histogram[x.threshold[0]], memory_order_relaxed) <= kMaxCand) {
      if (tid == 0u)
        atomic_store_explicit(&x.candidate_count, 0u, memory_order_relaxed);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint b = tid; b < complete; b += kSelectThreads) {
        const uint v = as_type<uint>(s[b]);
        if ((v & prefix_mask) == prefix) {
          const uint idx = atomic_fetch_add_explicit(&x.candidate_count, 1u, memory_order_relaxed);
          x.candidates[idx] = v;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      cand_count = atomic_load_explicit(&x.candidate_count, memory_order_relaxed);
      gathered = true;
    }
  }

  qsa_emit_bitmap_fallback<kBits, kMaxCand>(s, complete, words, bits, prefix, prefix_mask,
                                            wanted, all, x, lane, sg);
}

// ============================================================================
// Optimized Select Kernel: 12-bit (4096-bin) Pass 1 + Fused Pass 2 (`simd_ballot`
// bitmap emit + TGEM bin0 gather <= 1920), 100% bit-exact fallback on ties/overflow
// ============================================================================
kernel void qsa_indexer_select_2pass(device const float *scores [[buffer(0)]],
                                     device uint *bitmaps [[buffer(1)]],
                                     constant QsaIndexerSelectParams &p [[buffer(2)]],
                                     uint row [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint kBits = 12u;
  constexpr uint kBins = 1u << kBits;
  constexpr uint kMaxCand = 1920u;
  constexpr uint kSimdgroups = kSelectThreads / 32u;
  threadgroup QsaSelectScratch<kBits, kMaxCand> x;

  if (row >= p.rows)
    return;
  const uint complete = p.history_blocks ? p.history_blocks
                                         : (p.first_position + p.row_offset + row + 1u) / kBlock;
  const uint words = min(p.mask_words, (complete + QSA_TILE_SLACK) / 32u + 1u);
  device const float *s = scores + ulong(row) * p.score_stride;
  device uint *bits = bitmaps + (ulong(p.row_offset) + row) * p.mask_words;

  if (complete <= p.top_blocks) {
    for (uint w = tid; w < words; w += kSelectThreads) {
      const uint first = w * 32u;
      const uint end = complete + 1u;
      bits[w] = (first >= end) ? 0u : ((end - first >= 32u) ? ~0u : ((1u << (end - first)) - 1u));
    }
    return;
  }

  // Pass 1: 12-bit top-of-float histogram (scores >= 0, so uint order == float order).
  for (uint i = tid; i < kBins; i += kSelectThreads)
    atomic_store_explicit(&x.histogram[i], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr uint kShift0 = 31u - kBits;
  for (uint b = tid; b < complete; b += kSelectThreads)
    atomic_fetch_add_explicit(&x.histogram[as_type<uint>(s[b]) >> kShift0], 1u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  qsa_radix_threshold<kBits, kMaxCand>(x, kBins, p.top_blocks, tid, lane, sg);
  const uint bin0 = x.threshold[0];
  uint prefix = bin0 << kShift0;
  uint prefix_mask = (kBins - 1u) << kShift0;
  uint wanted = x.threshold[1];
  bool all = x.threshold[2] != 0u;
  const uint bin0_count = atomic_load_explicit(&x.histogram[bin0], memory_order_relaxed);

  // Fast 2-pass path: emit all strictly-above bits via simd_ballot in Pass 2 while
  // gathering bin0's (score, block) pairs into TGEM (<= 1920 candidates).
  if (all || bin0_count <= kMaxCand) {
    if (!all && tid == 0u)
      atomic_store_explicit(&x.candidate_count, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint per = (words + kSimdgroups - 1u) / kSimdgroups;
    const uint w0 = min(sg * per, words);
    const uint w1 = min(w0 + per, words);
    for (uint w = w0; w < w1; ++w) {
      const uint b = w * 32u + lane;
      const uint v = (b < complete) ? as_type<uint>(s[b]) : 0u;
      const uint top = v >> kShift0;
      const bool take = (b < complete) && (all ? (top >= bin0) : (top > bin0));
      uint word = uint(static_cast<simd_vote::vote_t>(simd_ballot(take)));
      if (w == complete / 32u)
        word |= 1u << (complete % 32u);
      if (lane == 0u)
        bits[w] = word;
      if (!all && b < complete && top == bin0) {
        const uint idx = atomic_fetch_add_explicit(&x.candidate_count, 1u, memory_order_relaxed);
        x.candidates[idx] = v;
        x.candidate_blocks[idx] = b;
      }
    }
    if (all)
      return;

    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint count = atomic_load_explicit(&x.candidate_count, memory_order_relaxed);
    // Use zero-loop 1-bin/thread 8-bit (256-bin) sub-passes over the small TGEM
    // candidate list: 16x fewer histogram clears and zero threshold loop overhead.
    constexpr uint kSubBits = 8u;
    static_assert((1u << kSubBits) <= kSelectThreads, "sub-pass bins fit 1 bin/thread");
    for (int high = 30 - int(kBits); high >= 0 && !all; high -= int(kSubBits)) {
      const uint width = min(kSubBits, uint(high) + 1u);
      const uint shift = uint(high) + 1u - width;
      const uint bins = 1u << width;

      if (tid < bins)
        atomic_store_explicit(&x.histogram[tid], 0u, memory_order_relaxed);
      threadgroup_barrier(mem_flags::mem_threadgroup);

      for (uint i = tid; i < count; i += kSelectThreads) {
        const uint v = x.candidates[i];
        if ((v & prefix_mask) == prefix)
          atomic_fetch_add_explicit(&x.histogram[(v >> shift) & (bins - 1u)], 1u, memory_order_relaxed);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      qsa_fast_threshold(x.histogram, x.simd_counts, x.threshold, bins, wanted, tid, lane, sg);
      prefix |= x.threshold[0] << shift;
      prefix_mask |= (bins - 1u) << shift;
      wanted = x.threshold[1];
      all = x.threshold[2] != 0u;
    }

    if (all) {
      threadgroup_barrier(mem_flags::mem_device);
      device atomic_uint *atomic_bits = reinterpret_cast<device atomic_uint *>(bits);
      for (uint i = tid; i < count; i += kSelectThreads) {
        if ((x.candidates[i] & prefix_mask) >= prefix) {
          const uint b = x.candidate_blocks[i];
          atomic_fetch_or_explicit(&atomic_bits[b / 32u], 1u << (b % 32u), memory_order_relaxed);
        }
      }
      return;
    }
  } else {
    for (int high = 30 - int(kBits); high >= 0 && !all; high -= int(kBits)) {
      const uint width = min(kBits, uint(high) + 1u);
      const uint shift = uint(high) + 1u - width;
      const uint bins = 1u << width;

      for (uint i = tid; i < bins; i += kSelectThreads)
        atomic_store_explicit(&x.histogram[i], 0u, memory_order_relaxed);
      threadgroup_barrier(mem_flags::mem_threadgroup);

      for (uint b = tid; b < complete; b += kSelectThreads) {
        const uint v = as_type<uint>(s[b]);
        if ((v & prefix_mask) == prefix)
          atomic_fetch_add_explicit(&x.histogram[(v >> shift) & (bins - 1u)], 1u, memory_order_relaxed);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      qsa_radix_threshold<kBits, kMaxCand>(x, bins, wanted, tid, lane, sg);
      prefix |= x.threshold[0] << shift;
      prefix_mask |= (bins - 1u) << shift;
      wanted = x.threshold[1];
      all = x.threshold[2] != 0u;
    }
  }

  // Exact tie-break / overflow fallback (guarantees deterministic earlier-block priority).
  qsa_emit_bitmap_fallback<kBits, kMaxCand>(s, complete, words, bits, prefix, prefix_mask,
                                            wanted, all, x, lane, sg);
}

// ============================================================================
// Tile-Union Block-List Builder: compacts 8 rows' bitmaps per tile into
// `(block << 8) | row_mask` entries for sparse attention.
// ============================================================================
kernel void qsa_build_block_lists(device const uint *bitmaps [[buffer(0)]],
                                  device uint *block_lists [[buffer(1)]],
                                  device uint *list_counts [[buffer(2)]],
                                  constant QsaBlockListParams &p [[buffer(3)]],
                                  uint tile [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]]) {
  if (tile >= p.num_tiles)
    return;

  const uint row0 = tile * QSA_ROWS_PER_TILE;
  const uint active_rows = min(QSA_ROWS_PER_TILE, p.total_rows - row0);
  const uint last_complete = (p.first_position + row0 + active_rows) / kBlock;
  const uint total_blocks = last_complete + 1u;
  const uint words = min(p.mask_words, (total_blocks + 31u) / 32u);

  threadgroup uint sg_totals[8];
  threadgroup uint block_base;
  if (tid == 0u)
    block_base = 0u;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device uint *dst = block_lists + ulong(tile) * p.max_list_entries;

  // Process 8 words (256 blocks) per iteration — 1 thread per block, preserving
  // strictly ascending block order in the compacted tile block list.
  for (uint w_base = 0; w_base < words; w_base += 8u) {
    const uint w = w_base + sg;
    const uint b = w * 32u + lane;
    uint row_mask = 0u;
    if (w < words && b < total_blocks) {
      for (uint r = 0; r < active_rows; ++r) {
        const uint word = bitmaps[(ulong(row0 + r) * p.mask_words) + w];
        row_mask |= ((word >> lane) & 1u) << r;
      }
    }
    const uint has = row_mask != 0u ? 1u : 0u;
    const uint sg_prefix = simd_prefix_exclusive_sum(has);
    const uint sg_sum = simd_sum(has);
    if (lane == 0u)
      sg_totals[sg] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint prior = 0u;
    for (uint g = 0; g < sg; ++g)
      prior += sg_totals[g];
    const uint iter_total = prior + sg_sum;
    if (has) {
      const uint out_idx = block_base + prior + sg_prefix;
      if (out_idx < p.max_list_entries)
        dst[out_idx] = (b << QSA_BLOCK_ROW_BITS) | row_mask;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 7u && lane == 0u)
      block_base += iter_total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (tid == 0u)
    list_counts[tile] = min(block_base, p.max_list_entries);
}
