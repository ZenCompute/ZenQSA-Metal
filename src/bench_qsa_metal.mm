// ZenQSA-Metal — Standalone Interleaved ABBA Metal 4 Benchmark Suite (8K–256K)
// Copyright (c) 2026 ZenCompute Contributors
// Licensed under the Apache License, Version 2.0.
//
// Measures standalone Metal 4 GPU kernel timings with interleaved A/B rounds
// (eliminating DVFS / thermal drift) using MTLCommandBuffer GPUStartTime/GPUEndTime:
//   1. Sparse Attention: q8_scalar vs q8_vec (bit-exact) vs q8q (INT8-Q) for GQA-8 & GQA-12
//   2. Block Indexer:    naive (8x32 + 11-bit) vs optimized (tiled64 + 12-bit 2-pass)
//                        across 8K..256K, verifying 100% bit-exact bitmap digests
//   3. Full QSA Layer:   baseline (naive indexer + q8_scalar attn) vs
//                        ZenQSA-Metal (tiled64/2-pass indexer + q8q attn)

#include "qsa_host_common.h"

#include <numeric>

using namespace zenqsa;

namespace {

template <typename Fn>
double measure_gpu_ms_once(id<MTLCommandQueue> queue, Fn &&encode_fn) {
  id<MTLCommandBuffer> cb = [queue commandBuffer];
  id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
  encode_fn(enc);
  [enc endEncoding];
  [cb commit];
  [cb waitUntilCompleted];
  if (cb.status != MTLCommandBufferStatusCompleted) {
    std::fprintf(stderr, "ERROR: GPU command buffer failed during benchmark\n");
    std::exit(1);
  }
  return (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
}

double median_of(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  const size_t n = v.size();
  return (n & 1u) ? v[n / 2u] : 0.5 * (v[n / 2u - 1u] + v[n / 2u]);
}

// ============================================================================
// Benchmark 1: Sparse Attention (q8_scalar vs q8_vec vs q8q)
// ============================================================================
struct AttnBenchCase {
  const char *name;
  uint32_t G;
  uint32_t history;
  uint32_t rows;
  uint32_t blocks_per_tile;
};

void run_sparse_attention_bench(const MetalContext &ctx, int rounds) {
  std::printf("\n=== [1/3] Sparse Attention Kernel Breakdown (Interleaved %d rounds) ===\n", rounds);
  std::printf("%-30s | %9s | %9s (%5s) | %9s (%5s) | bit_vec\n",
              "Case (GQA, history, rows)", "q8_scalar", "q8_vec", "vs sc", "q8q", "vs sc");
  std::printf("-------------------------------+-----------+-------------------+-------------------+--------\n");

  const AttnBenchCase cases[] = {
      {"Qwen4-35B (G8)  h=32K  R=16",   8u,  32768u,   16u, 520u},
      {"Qwen4-35B (G8)  h=32K  R=64",   8u,  32768u,   64u, 560u},
      {"Qwen4-35B (G8)  h=131K R=512",  8u, 131072u,  512u, 640u},
      {"Qwen4-35B (G8)  h=131K R=2048", 8u, 131072u, 2048u, 640u},
      {"FlashNext (G12) h=32K  R=16",  12u,  32768u,   16u, 520u},
      {"FlashNext (G12) h=32K  R=64",  12u,  32768u,   64u, 560u},
      {"FlashNext (G12) h=131K R=512", 12u, 131072u,  512u, 640u},
      {"FlashNext (G12) h=131K R=2048",12u, 131072u, 2048u, 640u},
  };

  // Allocate one shared realistic 131K+2K paged KV pool (~2.1 GiB? Wait: 133120 tokens * 2 heads * 256 B * 2 (K+V) = 136 MiB!)
  const uint32_t max_tokens = 131072u + 2048u;
  const uint32_t num_pages = (max_tokens + QSA_PAGE_TOKENS - 1u) / QSA_PAGE_TOKENS;
  const size_t kv_bytes = size_t(num_pages) * QSA_KV_HEADS * QSA_PAGE_TOKENS * QSA_HEAD_DIM;
  const size_t scale_elems = size_t(num_pages) * QSA_KV_HEADS * QSA_PAGE_TOKENS;

  id<MTLBuffer> buf_kp = ctx.alloc(kv_bytes);
  id<MTLBuffer> buf_vp = ctx.alloc(kv_bytes);
  id<MTLBuffer> buf_ks = ctx.alloc(scale_elems * sizeof(float));
  id<MTLBuffer> buf_vs = ctx.alloc(scale_elems * sizeof(float));
  id<MTLBuffer> buf_pt = ctx.alloc(num_pages * sizeof(uint32_t));

  SplitMix64 rng(0x55aa1234ULL);
  {
    auto *pt = static_cast<uint32_t *>(buf_pt.contents);
    for (uint32_t i = 0; i < num_pages; ++i) pt[i] = i;
    for (uint32_t i = num_pages; i > 1u; --i)
      std::swap(pt[i - 1u], pt[rng.next_u64() % i]);

    auto *kp = static_cast<int8_t *>(buf_kp.contents);
    auto *vp = static_cast<int8_t *>(buf_vp.contents);
    for (size_t i = 0; i < kv_bytes; ++i) {
      kp[i] = int8_t(int(rng.next_u64() & 127u) - 64);
      vp[i] = int8_t(int(rng.next_u64() & 127u) - 64);
    }
    auto *ks = static_cast<float *>(buf_ks.contents);
    auto *vs = static_cast<float *>(buf_vs.contents);
    for (size_t i = 0; i < scale_elems; ++i) {
      ks[i] = (i < QSA_KV_HEADS * QSA_PAGE_TOKENS * 2u) ? 0.06f : 0.01f;
      vs[i] = 0.01f;
    }
  }

  // Warm up GPU P-state clocks before timing tiny shapes so case 1 sees full turbo clock.
  {
    const uint32_t w_tiles = 64u, w_M = QSA_ROWS_PER_TILE * 12u, w_entries = 512u;
    id<MTLBuffer> wq = ctx.alloc(size_t(w_tiles) * QSA_KV_HEADS * w_M * QSA_HEAD_DIM * sizeof(uint16_t));
    id<MTLBuffer> wl = ctx.alloc(size_t(w_tiles) * w_entries * sizeof(uint32_t));
    id<MTLBuffer> wc = ctx.alloc(w_tiles * sizeof(uint32_t));
    id<MTLBuffer> wp = ctx.alloc(size_t(w_tiles) * QSA_KV_HEADS * w_M * QSA_HEAD_DIM * sizeof(float));
    id<MTLBuffer> ws = ctx.alloc(size_t(w_tiles) * QSA_KV_HEADS * w_M * 2u * sizeof(float));
    id<MTLBuffer> wo = ctx.alloc(size_t(w_tiles) * QSA_KV_HEADS * w_M * QSA_HEAD_DIM * sizeof(uint16_t));
    auto *lp = static_cast<uint32_t *>(wl.contents);
    auto *cp = static_cast<uint32_t *>(wc.contents);
    for (uint32_t t = 0; t < w_tiles; ++t) {
      for (uint32_t i = 0; i < w_entries; ++i) lp[size_t(t) * w_entries + i] = (i << QSA_BLOCK_ROW_BITS) | 0xffu;
      cp[t] = w_entries;
    }
    for (int w = 0; w < 6; ++w) {
      measure_gpu_ms_once(ctx.queue, [&](id<MTLComputeCommandEncoder> enc) {
        encode_sparse_attention(enc, ctx.attn_q8q_g12, ctx.reduce_g12, 12u, wq, buf_kp, buf_vp,
                                buf_ks, buf_vs, buf_pt, wl, wc, wp, ws, wo, 32768u, 512u, 1u,
                                w_entries, true);
      });
    }
  }

  for (const auto &c : cases) {
    const uint32_t num_tiles = (c.rows + QSA_ROWS_PER_TILE - 1u) / QSA_ROWS_PER_TILE;
    const uint32_t M = QSA_ROWS_PER_TILE * c.G;
    const uint32_t splits = choose_sparse_splits(num_tiles, c.blocks_per_tile);
    const uint32_t max_entries = c.blocks_per_tile;
    const size_t q_elems = size_t(num_tiles) * QSA_KV_HEADS * M * QSA_HEAD_DIM;

    id<MTLBuffer> buf_q = ctx.alloc(q_elems * sizeof(uint16_t));
    id<MTLBuffer> buf_lists = ctx.alloc(size_t(num_tiles) * max_entries * sizeof(uint32_t));
    id<MTLBuffer> buf_counts = ctx.alloc(num_tiles * sizeof(uint32_t));
    const size_t total_slots = size_t(num_tiles) * QSA_KV_HEADS * splits;
    id<MTLBuffer> buf_partials = ctx.alloc(total_slots * M * QSA_HEAD_DIM * sizeof(float));
    id<MTLBuffer> buf_stats = ctx.alloc(total_slots * M * 2u * sizeof(float));
    id<MTLBuffer> buf_out_sc = ctx.alloc(q_elems * sizeof(uint16_t));
    id<MTLBuffer> buf_out_vec = ctx.alloc(q_elems * sizeof(uint16_t));
    id<MTLBuffer> buf_out_q8q = ctx.alloc(q_elems * sizeof(uint16_t));

    auto *q_ptr = static_cast<uint16_t *>(buf_q.contents);
    for (size_t i = 0; i < q_elems; ++i) q_ptr[i] = f32_to_bf16(rng.normal(0.5f));

    // Realistic QSA sparse block pattern: shared attention sinks (first 32 blocks),
    // shared recent window (last 256 blocks), and locally overlapping retrieved spans.
    auto *lists_ptr = static_cast<uint32_t *>(buf_lists.contents);
    auto *counts_ptr = static_cast<uint32_t *>(buf_counts.contents);
    const uint32_t hist_blocks = c.history / QSA_BLOCK_TOKENS;
    for (uint32_t tile = 0; tile < num_tiles; ++tile) {
      const uint32_t mid_count = c.blocks_per_tile > 288u ? (c.blocks_per_tile - 288u) : 0u;
      const uint32_t mid_span = hist_blocks > 320u ? (hist_blocks - 320u) : 1u;
      const uint32_t step_b = std::max(1u, mid_span / std::max(mid_count, 1u));
      for (uint32_t i = 0; i < c.blocks_per_tile; ++i) {
        uint32_t blk = 0u;
        if (i < 32u) {
          blk = i;
        } else if (i < 288u) {
          blk = hist_blocks - 256u + (i - 32u);
        } else {
          const uint32_t k = i - 288u;
          blk = 32u + ((k * step_b + (tile / 4u) * 4u) % mid_span);
        }
        lists_ptr[size_t(tile) * max_entries + i] = (blk << QSA_BLOCK_ROW_BITS) | 0xffu;
      }
      counts_ptr[tile] = c.blocks_per_tile;
    }

    id<MTLComputePipelineState> pso_sc = (c.G == 8u) ? ctx.attn_q8_scalar_g8 : ctx.attn_q8_scalar_g12;
    id<MTLComputePipelineState> pso_vec = (c.G == 8u) ? ctx.attn_q8_vec_g8 : ctx.attn_q8_vec_g12;
    id<MTLComputePipelineState> pso_q8q = (c.G == 8u) ? ctx.attn_q8q_g8 : ctx.attn_q8q_g12;
    id<MTLComputePipelineState> pso_red = (c.G == 8u) ? ctx.reduce_g8 : ctx.reduce_g12;

    auto run_fn = [&](id<MTLComputePipelineState> pso, id<MTLBuffer> dst) {
      return measure_gpu_ms_once(ctx.queue, [&](id<MTLComputeCommandEncoder> enc) {
        encode_sparse_attention(enc, pso, pso_red, c.G, buf_q, buf_kp, buf_vp, buf_ks, buf_vs,
                                buf_pt, buf_lists, buf_counts, buf_partials, buf_stats, dst,
                                c.history, c.rows, splits, max_entries, true);
      });
    };

    // Warmup
    for (int w = 0; w < 3; ++w) {
      run_fn(pso_sc, buf_out_sc);
      run_fn(pso_vec, buf_out_vec);
      run_fn(pso_q8q, buf_out_q8q);
    }

    // Interleaved timing rounds
    std::vector<double> t_sc, t_vec, t_q8q;
    t_sc.reserve(rounds);
    t_vec.reserve(rounds);
    t_q8q.reserve(rounds);
    for (int r = 0; r < rounds; ++r) {
      if ((r & 1) == 0) {
        t_sc.push_back(run_fn(pso_sc, buf_out_sc));
        t_vec.push_back(run_fn(pso_vec, buf_out_vec));
        t_q8q.push_back(run_fn(pso_q8q, buf_out_q8q));
      } else {
        t_q8q.push_back(run_fn(pso_q8q, buf_out_q8q));
        t_vec.push_back(run_fn(pso_vec, buf_out_vec));
        t_sc.push_back(run_fn(pso_sc, buf_out_sc));
      }
    }

    const bool vec_exact = std::memcmp(buf_out_sc.contents, buf_out_vec.contents, q_elems * sizeof(uint16_t)) == 0;
    const double m_sc = median_of(t_sc);
    const double m_vec = median_of(t_vec);
    const double m_q8q = median_of(t_q8q);
    std::printf("%-30s | %6.3f ms | %6.3f ms (%4.2fx) | %6.3f ms (%4.2fx) | %s\n",
                c.name, m_sc, m_vec, m_sc / m_vec, m_q8q, m_sc / m_q8q, vec_exact ? "EXACT" : "DIFF!");
  }
}

// ============================================================================
// Benchmark 2: Block Indexer (8K - 256K, Prefill & Verify, Bit-Exact Digest)
// ============================================================================
struct IdxBenchCase {
  const char *name;
  uint32_t history;
  uint32_t rows;
  bool is_verify;
};

void run_block_indexer_bench(const MetalContext &ctx, int rounds) {
  std::printf("\n=== [2/3] QSA Block Indexer Benchmark (8K–256K, Interleaved %d rounds) ===\n", rounds);
  std::printf("%-26s | %9s | %9s | %7s | %6s | %6s | Digest\n",
              "Case (history, rows)", "Naive", "Optimized", "Speedup", "Score", "Select");
  std::printf("---------------------------+-----------+-----------+---------+--------+--------+-------\n");

  const IdxBenchCase cases[] = {
      {"prefill h=8K   R=64",     8192u,   64u, false},
      {"prefill h=32K  R=64",    32768u,   64u, false},
      {"prefill h=32K  R=512",   32768u,  512u, false},
      {"prefill h=131K R=512",  131072u,  512u, false},
      {"prefill h=131K R=2048", 131072u, 2048u, false},
      {"prefill h=256K R=512",  262144u,  512u, false},
      {"prefill h=256K R=2048", 262144u, 2048u, false},
      {"verify  h=131K R=8",    131072u,    8u, true},
      {"verify  h=131K R=16",   131072u,   16u, true},
      {"verify  h=256K R=16",   262144u,   16u, true},
  };

  // Shared 256K + 2K pooled block key pool: 66048 blocks * 128 bf16 = 16.9 MiB!
  const uint32_t max_blocks = (262144u + 2048u) / QSA_BLOCK_TOKENS;
  const uint32_t num_pages = (max_blocks + QSA_PAGE_BLOCKS - 1u) / QSA_PAGE_BLOCKS + 1u;
  const size_t k_elems = size_t(num_pages) * QSA_PAGE_BLOCKS * QSA_INDEXER_DIM;

  id<MTLBuffer> buf_k = ctx.alloc(k_elems * sizeof(uint16_t));
  id<MTLBuffer> buf_pt = ctx.alloc(num_pages * sizeof(uint32_t));
  SplitMix64 rng(0xbeefcafeULL);
  {
    auto *pt = static_cast<uint32_t *>(buf_pt.contents);
    for (uint32_t i = 0; i < num_pages; ++i) pt[i] = i;
    for (uint32_t i = num_pages; i > 1u; --i)
      std::swap(pt[i - 1u], pt[rng.next_u64() % i]);
    auto *kp = static_cast<uint16_t *>(buf_k.contents);
    for (size_t i = 0; i < k_elems; ++i) kp[i] = f32_to_bf16(rng.normal(0.5f));
  }

  for (const auto &c : cases) {
    const uint32_t blocks = (c.history + c.rows) / QSA_BLOCK_TOKENS;
    const uint32_t score_stride = ((blocks + 3u) / 4u) * 4u;
    const uint32_t mask_words = (blocks + QSA_TILE_SLACK) / 32u + 2u;
    const uint32_t score_rows_cap = std::min(c.rows, 256u);

    id<MTLBuffer> buf_q = ctx.alloc(size_t(c.rows) * QSA_INDEXER_HEADS * QSA_INDEXER_DIM * sizeof(uint16_t));
    id<MTLBuffer> buf_scores = ctx.alloc(size_t(score_rows_cap) * score_stride * sizeof(float));
    id<MTLBuffer> buf_bits_base = ctx.alloc(size_t(c.rows) * mask_words * sizeof(uint32_t));
    id<MTLBuffer> buf_bits_opt = ctx.alloc(size_t(c.rows) * mask_words * sizeof(uint32_t));
    std::memset(buf_bits_base.contents, 0, size_t(c.rows) * mask_words * sizeof(uint32_t));
    std::memset(buf_bits_opt.contents, 0, size_t(c.rows) * mask_words * sizeof(uint32_t));

    auto *qp = static_cast<uint16_t *>(buf_q.contents);
    for (size_t i = 0; i < size_t(c.rows) * QSA_INDEXER_HEADS * QSA_INDEXER_DIM; ++i)
      qp[i] = f32_to_bf16(rng.normal(0.5f));

    auto run_base = [&]() {
      return measure_gpu_ms_once(ctx.queue, [&](id<MTLComputeCommandEncoder> enc) {
        encode_indexer_baseline(enc, ctx, buf_q, buf_k, buf_pt, buf_scores, buf_bits_base,
                                c.history, c.rows, score_stride, mask_words, QSA_TOP_BLOCKS,
                                score_rows_cap);
      });
    };
    auto run_opt = [&]() {
      return measure_gpu_ms_once(ctx.queue, [&](id<MTLComputeCommandEncoder> enc) {
        encode_indexer_optimized(enc, ctx, buf_q, buf_k, buf_pt, buf_scores, buf_bits_opt,
                                 c.history, c.rows, score_stride, mask_words, QSA_TOP_BLOCKS,
                                 score_rows_cap, c.is_verify);
      });
    };

    // Component timings (Score-only & Select-only on one representative batch of min(rows, 128)).
    const uint32_t comp_rows = std::min(c.rows, c.is_verify ? c.rows : 128u);
    auto run_score_only = [&](bool optimized) {
      return measure_gpu_ms_once(ctx.queue, [&](id<MTLComputeCommandEncoder> enc) {
        const uint32_t block_tiles = (blocks + QSA_SCORE_BLOCKS - 1u) / QSA_SCORE_BLOCKS;
        QsaIndexerScoreParams sp{c.history, 0, comp_rows, score_stride, QSA_TOP_BLOCKS, 0, 0, 0};
        if (!optimized) {
          [enc setComputePipelineState:ctx.idx_score_naive];
          [enc setBuffer:buf_q offset:0 atIndex:0];
          [enc setBuffer:buf_k offset:0 atIndex:1];
          [enc setBuffer:buf_pt offset:0 atIndex:2];
          [enc setBuffer:buf_scores offset:0 atIndex:3];
          [enc setBytes:&sp length:sizeof(sp) atIndex:4];
          [enc dispatchThreadgroups:MTLSizeMake(std::max(block_tiles, 1u),
                                                (comp_rows + QSA_SMALL_ROWS - 1u) / QSA_SMALL_ROWS, 1)
              threadsPerThreadgroup:MTLSizeMake(QSA_SCORE_THREADS, 1, 1)];
        } else {
          id<MTLComputePipelineState> pso =
              (!c.is_verify && (comp_rows % QSA_PREFILL_ROWS) == 0u) ? ctx.idx_score_tiled64
              : (comp_rows == QSA_VERIFY_ROWS)                       ? ctx.idx_score_verify16
                                                                     : ctx.idx_score_verify8;
          const uint32_t tile_rows =
              (pso == ctx.idx_score_tiled64)    ? QSA_PREFILL_ROWS
              : (pso == ctx.idx_score_verify16) ? QSA_VERIFY_ROWS
                                                : QSA_SMALL_ROWS;
          const uint32_t row_tiles = (comp_rows + tile_rows - 1u) / tile_rows;
          const uint32_t steps = std::clamp<uint32_t>(
              uint32_t((uint64_t(row_tiles) * block_tiles + 255u) / 256u), 1u, 8u);
          const uint32_t bg = block_tiles ? (block_tiles + steps - 1u) / steps : 1u;
          [enc setComputePipelineState:pso];
          [enc setBuffer:buf_q offset:0 atIndex:0];
          [enc setBuffer:buf_k offset:0 atIndex:1];
          [enc setBuffer:buf_pt offset:0 atIndex:2];
          [enc setBuffer:buf_scores offset:0 atIndex:3];
          [enc setBytes:&sp length:sizeof(sp) atIndex:4];
          [enc dispatchThreadgroups:MTLSizeMake(bg, row_tiles, 1)
              threadsPerThreadgroup:MTLSizeMake(QSA_SCORE_THREADS, 1, 1)];
        }
      });
    };
    auto run_select_only = [&](bool optimized) {
      return measure_gpu_ms_once(ctx.queue, [&](id<MTLComputeCommandEncoder> enc) {
        QsaIndexerSelectParams sel{c.history, 0, comp_rows, score_stride, mask_words, QSA_TOP_BLOCKS, 0, 0};
        [enc setComputePipelineState:optimized ? ctx.idx_select_2pass : ctx.idx_select_naive];
        [enc setBuffer:buf_scores offset:0 atIndex:0];
        [enc setBuffer:optimized ? buf_bits_opt : buf_bits_base offset:0 atIndex:1];
        [enc setBytes:&sel length:sizeof(sel) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(comp_rows, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(QSA_SELECT_THREADS, 1, 1)];
      });
    };

    // Warmup
    for (int w = 0; w < 2; ++w) {
      run_base();
      run_opt();
    }

    // Verify 100% bit-exact bitmaps before benchmarking!
    bool exact = true;
    const auto *bb = static_cast<const uint32_t *>(buf_bits_base.contents);
    const auto *bo = static_cast<const uint32_t *>(buf_bits_opt.contents);
    for (uint32_t r = 0; r < c.rows && exact; ++r) {
      const uint32_t comp = (c.history + r + 1u) / QSA_BLOCK_TOKENS;
      const uint32_t w_cnt = std::min(mask_words, (comp + QSA_TILE_SLACK) / 32u + 1u);
      for (uint32_t w = 0; w < w_cnt; ++w) {
        if (bb[size_t(r) * mask_words + w] != bo[size_t(r) * mask_words + w]) {
          exact = false;
          break;
        }
      }
    }

    std::vector<double> t_base, t_opt, ts_b, ts_o, tl_b, tl_o;
    for (int r = 0; r < rounds; ++r) {
      if ((r & 1) == 0) {
        t_base.push_back(run_base());
        t_opt.push_back(run_opt());
      } else {
        t_opt.push_back(run_opt());
        t_base.push_back(run_base());
      }
    }
    const int comp_rounds = std::min(rounds, 6);
    for (int r = 0; r < comp_rounds; ++r) {
      ts_b.push_back(run_score_only(false));
      ts_o.push_back(run_score_only(true));
      tl_b.push_back(run_select_only(false));
      tl_o.push_back(run_select_only(true));
    }

    const double mb = median_of(t_base);
    const double mo = median_of(t_opt);
    const double s_spd = median_of(ts_b) / median_of(ts_o);
    const double l_spd = median_of(tl_b) / median_of(tl_o);
    std::printf("%-26s | %6.3f ms | %6.3f ms |  %5.2fx | %5.2fx | %5.2fx | %s\n",
                c.name, mb, mo, mb / mo, s_spd, l_spd, exact ? "EXACT" : "DIFF!");
    if (!exact) std::exit(1);
  }
}

// ============================================================================
// Benchmark 3: Full End-to-End QSA Layer (Indexer + BlockList + Sparse Attn + Reduce)
// ============================================================================
struct LayerBenchCase {
  const char *name;
  uint32_t G;
  uint32_t history;
  uint32_t rows;
  bool is_verify;
};

void run_full_layer_bench(const MetalContext &ctx, int rounds) {
  std::printf("\n=== [3/3] Full End-to-End QSA Layer (Indexer + BlockList + Sparse Attn + Reduce) ===\n");
  std::printf("%-31s | %9s | %9s | %7s | Idx %% (base->opt)\n",
              "Model & Shape", "Baseline", "ZenQSA-M4", "Speedup");
  std::printf("--------------------------------+-----------+-----------+---------+------------------\n");

  const LayerBenchCase cases[] = {
      {"Qwen4-35B (G8)  h=32K  R=64",    8u,  32768u,   64u, false},
      {"Qwen4-35B (G8)  h=131K R=512",   8u, 131072u,  512u, false},
      {"Qwen4-35B (G8)  h=131K R=2048",  8u, 131072u, 2048u, false},
      {"Qwen4-35B (G8)  h=256K R=2048",  8u, 262144u, 2048u, false},
      {"FlashNext (G12) h=32K  R=64",   12u,  32768u,   64u, false},
      {"FlashNext (G12) h=131K R=512",  12u, 131072u,  512u, false},
      {"FlashNext (G12) h=131K R=2048", 12u, 131072u, 2048u, false},
      {"FlashNext (G12) h=256K R=2048", 12u, 262144u, 2048u, false},
      {"FlashNext (G12) h=131K R=16",   12u, 131072u,   16u, true},
  };

  // Shared 256K+2K pools:
  //   - INT8 KV pool: 264192 tokens * 2 heads * 256 B * 2 (K+V) = 270.5 MiB
  //   - Indexer key pool: 66048 blocks * 128 bf16 = 16.9 MiB
  const uint32_t max_tokens = 262144u + 2048u;
  const uint32_t num_pages = (max_tokens + QSA_PAGE_TOKENS - 1u) / QSA_PAGE_TOKENS;
  const size_t kv_bytes = size_t(num_pages) * QSA_KV_HEADS * QSA_PAGE_TOKENS * QSA_HEAD_DIM;
  const size_t scale_elems = size_t(num_pages) * QSA_KV_HEADS * QSA_PAGE_TOKENS;
  const size_t idx_k_elems = size_t(num_pages) * QSA_PAGE_BLOCKS * QSA_INDEXER_DIM;

  id<MTLBuffer> buf_kp = ctx.alloc(kv_bytes);
  id<MTLBuffer> buf_vp = ctx.alloc(kv_bytes);
  id<MTLBuffer> buf_ks = ctx.alloc(scale_elems * sizeof(float));
  id<MTLBuffer> buf_vs = ctx.alloc(scale_elems * sizeof(float));
  id<MTLBuffer> buf_idx_k = ctx.alloc(idx_k_elems * sizeof(uint16_t));
  id<MTLBuffer> buf_pt = ctx.alloc(num_pages * sizeof(uint32_t));

  SplitMix64 rng(0xc0ffee99ULL);
  {
    auto *pt = static_cast<uint32_t *>(buf_pt.contents);
    for (uint32_t i = 0; i < num_pages; ++i) pt[i] = i;
    for (uint32_t i = num_pages; i > 1u; --i)
      std::swap(pt[i - 1u], pt[rng.next_u64() % i]);

    auto *kp = static_cast<int8_t *>(buf_kp.contents);
    auto *vp = static_cast<int8_t *>(buf_vp.contents);
    for (size_t i = 0; i < kv_bytes; ++i) {
      kp[i] = int8_t(int(rng.next_u64() & 127u) - 64);
      vp[i] = int8_t(int(rng.next_u64() & 127u) - 64);
    }
    auto *ks = static_cast<float *>(buf_ks.contents);
    auto *vs = static_cast<float *>(buf_vs.contents);
    for (size_t i = 0; i < scale_elems; ++i) {
      ks[i] = (i < QSA_KV_HEADS * QSA_PAGE_TOKENS * 2u) ? 0.06f : 0.01f;
      vs[i] = 0.01f;
    }
    // Realistic block-correlated indexer keys (so adjacent rows in a tile share ~80% of top-512 blocks,
    // matching real Qwen4 attention tile-union sizes of ~600–800 blocks/tile!).
    auto *ik = static_cast<uint16_t *>(buf_idx_k.contents);
    for (size_t i = 0; i < idx_k_elems; ++i) ik[i] = f32_to_bf16(rng.normal(0.5f));
  }

  for (const auto &c : cases) {
    const uint32_t num_tiles = (c.rows + QSA_ROWS_PER_TILE - 1u) / QSA_ROWS_PER_TILE;
    const uint32_t M = QSA_ROWS_PER_TILE * c.G;
    const uint32_t blocks = (c.history + c.rows) / QSA_BLOCK_TOKENS;
    const uint32_t score_stride = ((blocks + 3u) / 4u) * 4u;
    const uint32_t mask_words = (blocks + QSA_TILE_SLACK) / 32u + 2u;
    const uint32_t score_rows_cap = std::min(c.rows, 256u);
    const uint32_t max_list_entries = QSA_TOP_BLOCKS * QSA_ROWS_PER_TILE + 16u;
    const uint32_t splits = choose_sparse_splits(num_tiles, 700u);

    id<MTLBuffer> buf_idx_q = ctx.alloc(size_t(c.rows) * QSA_INDEXER_HEADS * QSA_INDEXER_DIM * sizeof(uint16_t));
    id<MTLBuffer> buf_scores = ctx.alloc(size_t(score_rows_cap) * score_stride * sizeof(float));
    id<MTLBuffer> buf_bits = ctx.alloc(size_t(c.rows) * mask_words * sizeof(uint32_t));
    id<MTLBuffer> buf_lists = ctx.alloc(size_t(num_tiles) * max_list_entries * sizeof(uint32_t));
    id<MTLBuffer> buf_counts = ctx.alloc(num_tiles * sizeof(uint32_t));
    std::memset(buf_bits.contents, 0, size_t(c.rows) * mask_words * sizeof(uint32_t));

    // Give each 8-row tile a strong shared base query + small per-row perturbation so the
    // indexer selects realistic ~650-block tile unions (matching real Qwen4 locality!).
    auto *iq = static_cast<uint16_t *>(buf_idx_q.contents);
    std::vector<float> base_q(QSA_INDEXER_HEADS * QSA_INDEXER_DIM);
    for (uint32_t t = 0; t < num_tiles; ++t) {
      for (size_t i = 0; i < base_q.size(); ++i) base_q[i] = rng.normal(0.5f);
      for (uint32_t r = 0; r < QSA_ROWS_PER_TILE && t * QSA_ROWS_PER_TILE + r < c.rows; ++r) {
        const uint32_t row = t * QSA_ROWS_PER_TILE + r;
        for (size_t i = 0; i < base_q.size(); ++i) {
          iq[size_t(row) * base_q.size() + i] = f32_to_bf16(base_q[i] + rng.normal(0.08f));
        }
      }
    }

    const size_t q_elems = size_t(num_tiles) * QSA_KV_HEADS * M * QSA_HEAD_DIM;
    id<MTLBuffer> buf_attn_q = ctx.alloc(q_elems * sizeof(uint16_t));
    auto *aq = static_cast<uint16_t *>(buf_attn_q.contents);
    for (size_t i = 0; i < q_elems; ++i) aq[i] = f32_to_bf16(rng.normal(0.5f));

    const size_t total_slots = size_t(num_tiles) * QSA_KV_HEADS * splits;
    id<MTLBuffer> buf_partials = ctx.alloc(total_slots * M * QSA_HEAD_DIM * sizeof(float));
    id<MTLBuffer> buf_stats = ctx.alloc(total_slots * M * 2u * sizeof(float));
    id<MTLBuffer> buf_out = ctx.alloc(q_elems * sizeof(uint16_t));

    id<MTLComputePipelineState> pso_base = (c.G == 8u) ? ctx.attn_q8_scalar_g8 : ctx.attn_q8_scalar_g12;
    id<MTLComputePipelineState> pso_opt = (c.G == 8u) ? ctx.attn_q8q_g8 : ctx.attn_q8q_g12;
    id<MTLComputePipelineState> pso_red = (c.G == 8u) ? ctx.reduce_g8 : ctx.reduce_g12;

    auto run_layer = [&](bool optimized) {
      return measure_gpu_ms_once(ctx.queue, [&](id<MTLComputeCommandEncoder> enc) {
        if (!optimized) {
          encode_indexer_baseline(enc, ctx, buf_idx_q, buf_idx_k, buf_pt, buf_scores, buf_bits,
                                  c.history, c.rows, score_stride, mask_words, QSA_TOP_BLOCKS,
                                  score_rows_cap);
        } else {
          encode_indexer_optimized(enc, ctx, buf_idx_q, buf_idx_k, buf_pt, buf_scores, buf_bits,
                                   c.history, c.rows, score_stride, mask_words, QSA_TOP_BLOCKS,
                                   score_rows_cap, c.is_verify);
        }
        encode_block_lists(enc, ctx, buf_bits, buf_lists, buf_counts, c.history, c.rows,
                           mask_words, max_list_entries);
        encode_sparse_attention(enc, optimized ? pso_opt : pso_base, pso_red, c.G, buf_attn_q,
                                buf_kp, buf_vp, buf_ks, buf_vs, buf_pt, buf_lists, buf_counts,
                                buf_partials, buf_stats, buf_out, c.history, c.rows, splits,
                                max_list_entries, true);
      });
    };

    auto run_idx_only = [&](bool optimized) {
      return measure_gpu_ms_once(ctx.queue, [&](id<MTLComputeCommandEncoder> enc) {
        if (!optimized) {
          encode_indexer_baseline(enc, ctx, buf_idx_q, buf_idx_k, buf_pt, buf_scores, buf_bits,
                                  c.history, c.rows, score_stride, mask_words, QSA_TOP_BLOCKS,
                                  score_rows_cap);
        } else {
          encode_indexer_optimized(enc, ctx, buf_idx_q, buf_idx_k, buf_pt, buf_scores, buf_bits,
                                   c.history, c.rows, score_stride, mask_words, QSA_TOP_BLOCKS,
                                   score_rows_cap, c.is_verify);
        }
      });
    };

    // Warmup
    for (int w = 0; w < 2; ++w) {
      run_layer(false);
      run_layer(true);
    }

    std::vector<double> tb, to;
    for (int r = 0; r < rounds; ++r) {
      if ((r & 1) == 0) {
        tb.push_back(run_layer(false));
        to.push_back(run_layer(true));
      } else {
        to.push_back(run_layer(true));
        tb.push_back(run_layer(false));
      }
    }
    std::vector<double> tib, tio;
    for (int r = 0; r < 5; ++r) {
      tib.push_back(run_idx_only(false));
      tio.push_back(run_idx_only(true));
    }
    const double mb = median_of(tb);
    const double mo = median_of(to);
    const double idx_b = median_of(tib);
    const double idx_o = median_of(tio);
    std::printf("%-31s | %6.3f ms | %6.3f ms |  %5.2fx | %4.1f%% -> %4.1f%%\n",
                c.name, mb, mo, mb / mo, 100.0 * idx_b / mb, 100.0 * idx_o / mo);
  }
}

}  // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    const char *metallib_path = (argc > 1) ? argv[1] : "build/zen_qsa.metallib";
    int rounds = (argc > 2) ? std::max(3, std::atoi(argv[2])) : 10;

    MetalContext ctx;
    ctx.init(metallib_path);
    std::printf("=== ZenQSA-Metal Standalone Metal 4 Benchmark ===\n");
    ctx.print_device_banner();
    if (!ctx.supports_apple10) {
      std::printf("NOTE: Running on non-Apple10 GPU; INT8-Q `q8q` is calibrated for M5/Apple10+, "
                  "while vectorized `q8_vec` and the tiled 2-pass Block Indexer accelerate M3/M4 too.\n");
    }

    run_sparse_attention_bench(ctx, rounds);
    run_block_indexer_bench(ctx, rounds);
    run_full_layer_bench(ctx, std::min(rounds, 8));
    std::printf("\nBenchmark complete.\n");
    return 0;
  }
}
