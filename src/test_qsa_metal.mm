// ZenQSA-Metal — Standalone Metal 4 FP64 CPU Oracle & Bit-Exact Verification Suite
// Copyright (c) 2026 ZenCompute Contributors
// Licensed under the Apache License, Version 2.0.

#include "qsa_host_common.h"

#include <numeric>

using namespace zenqsa;

namespace {

int g_failures = 0;

void check(bool cond, const char *msg) {
  if (!cond) {
    std::fprintf(stderr, "  [FAIL] %s\n", msg);
    ++g_failures;
  }
}

struct AccuracyStats {
  double cosine = 0.0;
  double max_abs = 0.0;
  double rel_l2 = 0.0;
};

AccuracyStats compare_bf16_vs_f64(const uint16_t *got, const double *ref, size_t n) {
  double dot = 0.0, ng = 0.0, nr = 0.0, err2 = 0.0, max_abs = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double g = double(bf16_to_f32(got[i]));
    const double r = ref[i];
    if (!std::isfinite(g) || !std::isfinite(r)) {
      return AccuracyStats{NAN, INFINITY, INFINITY};
    }
    dot += g * r;
    ng += g * g;
    nr += r * r;
    const double d = std::abs(g - r);
    err2 += d * d;
    max_abs = std::max(max_abs, d);
  }
  const double denom = std::sqrt(ng) * std::sqrt(nr);
  return AccuracyStats{
      denom > 0.0 ? (dot / denom) : (err2 == 0.0 ? 1.0 : 0.0),
      max_abs,
      nr > 0.0 ? std::sqrt(err2 / nr) : std::sqrt(err2),
  };
}

// Quantizes a vector of floats symmetrically to INT8 + per-token scale.
void quantize_token_int8(const float *src, int8_t *dst, float *scale_out, uint32_t dim) {
  float max_abs = 0.0f;
  for (uint32_t d = 0; d < dim; ++d)
    max_abs = std::max(max_abs, std::abs(src[d]));
  if (max_abs == 0.0f) {
    std::memset(dst, 0, dim);
    *scale_out = 0.0f;
    return;
  }
  const float scale = max_abs / 127.0f;
  const float inv = 127.0f / max_abs;
  for (uint32_t d = 0; d < dim; ++d) {
    float q = std::clamp(std::rint(src[d] * inv), -127.0f, 127.0f);
    dst[d] = int8_t(q);
  }
  *scale_out = scale;
}

// ============================================================================
// FP64 CPU Oracle: Sparse Paged Attention (matches INT8 KV + bf16 Q inputs)
// ============================================================================
std::vector<double> cpu_sparse_attention_oracle(
    uint32_t G,
    uint32_t total_rows,
    uint32_t first_position,
    const uint16_t *queries_bf16,
    const int8_t *k_pages,
    const int8_t *v_pages,
    const float *k_scales,
    const float *v_scales,
    const uint32_t *page_table,
    const uint32_t *block_lists,
    const uint32_t *list_counts,
    uint32_t max_list_entries,
    bool has_block_lists) {
  const uint32_t num_tiles = (total_rows + QSA_ROWS_PER_TILE - 1u) / QSA_ROWS_PER_TILE;
  const uint32_t M = QSA_ROWS_PER_TILE * G;
  const uint32_t D = QSA_HEAD_DIM;
  const double inv_sqrt_d = 1.0 / std::sqrt(double(D));
  const size_t page_stride = size_t(QSA_KV_HEADS) * QSA_PAGE_TOKENS * D;
  const size_t scale_page_stride = size_t(QSA_KV_HEADS) * QSA_PAGE_TOKENS;

  std::vector<double> out(size_t(num_tiles) * QSA_KV_HEADS * M * D, 0.0);

  for (uint32_t tile = 0; tile < num_tiles; ++tile) {
    const uint32_t tile_first_row = tile * QSA_ROWS_PER_TILE;
    const uint32_t active_rows = std::min(QSA_ROWS_PER_TILE, total_rows - tile_first_row);
    const uint32_t tile_first_pos = first_position + tile_first_row;
    const uint32_t history_blocks =
        (tile_first_pos + active_rows + QSA_BLOCK_TOKENS - 1u) / QSA_BLOCK_TOKENS;
    const uint32_t count = has_block_lists ? list_counts[tile] : history_blocks;

    for (uint32_t kv_head = 0; kv_head < QSA_KV_HEADS; ++kv_head) {
      const size_t tile_head = size_t(tile) * QSA_KV_HEADS + kv_head;
      for (uint32_t fused_row = 0; fused_row < M; ++fused_row) {
        const uint32_t row = std::min(fused_row / G, active_rows - 1u);
        const uint32_t causal_end = tile_first_pos + row + 1u;
        const uint16_t *q_row = queries_bf16 + (tile_head * M + fused_row) * D;

        bool q_has_nan = false;
        double q_f64[QSA_HEAD_DIM];
        for (uint32_t d = 0; d < D; ++d) {
          q_f64[d] = double(bf16_to_f32(q_row[d]));
          if (!std::isfinite(q_f64[d])) q_has_nan = true;
        }
        double *out_row = out.data() + (tile_head * M + fused_row) * D;
        if (q_has_nan) {
          for (uint32_t d = 0; d < D; ++d) out_row[d] = NAN;
          continue;
        }

        // Gather all attended token positions + scores.
        struct TokEntry {
          uint32_t phys_page;
          uint32_t page_tok;
          double score;
        };
        std::vector<TokEntry> toks;
        double max_score = -INFINITY;

        for (uint32_t i = 0; i < count; ++i) {
          const uint32_t entry = has_block_lists
                                     ? block_lists[size_t(tile) * max_list_entries + i]
                                     : ((i << QSA_BLOCK_ROW_BITS) | ((1u << QSA_ROWS_PER_TILE) - 1u));
          if (entry == QSA_NO_ENTRY || !((entry >> row) & 1u)) continue;
          const uint32_t block = entry >> QSA_BLOCK_ROW_BITS;
          if (block >= history_blocks) continue;
          const uint32_t phys_page = page_table[block / QSA_PAGE_BLOCKS];
          for (uint32_t t = 0; t < QSA_BLOCK_TOKENS; ++t) {
            const uint32_t pos = block * QSA_BLOCK_TOKENS + t;
            if (pos >= causal_end) continue;
            const uint32_t page_tok = (block % QSA_PAGE_BLOCKS) * QSA_BLOCK_TOKENS + t;
            const int8_t *k_vec = k_pages + size_t(phys_page) * page_stride +
                                  size_t(kv_head) * QSA_PAGE_TOKENS * D + size_t(page_tok) * D;
            const double ks = double(k_scales[size_t(phys_page) * scale_page_stride +
                                              size_t(kv_head) * QSA_PAGE_TOKENS + page_tok]);
            double dot = 0.0;
            for (uint32_t d = 0; d < D; ++d) dot += q_f64[d] * double(k_vec[d]);
            const double s = dot * ks * inv_sqrt_d;
            max_score = std::max(max_score, s);
            toks.push_back({phys_page, page_tok, s});
          }
        }

        if (toks.empty()) continue;
        double sum_exp = 0.0;
        double acc[QSA_HEAD_DIM] = {};
        for (const auto &tk : toks) {
          const double p = std::exp(tk.score - max_score);
          sum_exp += p;
          const int8_t *v_vec = v_pages + size_t(tk.phys_page) * page_stride +
                                size_t(kv_head) * QSA_PAGE_TOKENS * D + size_t(tk.page_tok) * D;
          const double vs = double(v_scales[size_t(tk.phys_page) * scale_page_stride +
                                            size_t(kv_head) * QSA_PAGE_TOKENS + tk.page_tok]);
          const double pv_w = p * vs;
          for (uint32_t d = 0; d < D; ++d) acc[d] += pv_w * double(v_vec[d]);
        }
        for (uint32_t d = 0; d < D; ++d) out_row[d] = acc[d] / sum_exp;
      }
    }
  }
  return out;
}

// ============================================================================
// Test 1: Sparse Attention Suite (GQA-8 & GQA-12, dense/sparse/growing/edge)
// ============================================================================
void run_sparse_attention_case(const MetalContext &ctx,
                               const char *label,
                               uint32_t G,
                               uint32_t first_position,
                               uint32_t total_rows,
                               uint32_t splits,
                               bool has_block_lists,
                               bool growing_maxima,
                               bool test_edge_rows,
                               uint64_t seed) {
  SplitMix64 rng(seed);
  const uint32_t num_tiles = (total_rows + QSA_ROWS_PER_TILE - 1u) / QSA_ROWS_PER_TILE;
  const uint32_t M = QSA_ROWS_PER_TILE * G;
  const uint32_t D = QSA_HEAD_DIM;
  const uint32_t total_tokens = first_position + total_rows;
  const uint32_t total_blocks = (total_tokens + QSA_BLOCK_TOKENS - 1u) / QSA_BLOCK_TOKENS;
  const uint32_t num_pages = (total_tokens + QSA_PAGE_TOKENS - 1u) / QSA_PAGE_TOKENS;

  // Shuffled physical page table to verify indirect paged KV gather.
  std::vector<uint32_t> h_page_table(num_pages);
  std::iota(h_page_table.begin(), h_page_table.end(), 0u);
  for (uint32_t i = num_pages; i > 1u; --i) {
    uint32_t j = uint32_t(rng.next_u64() % i);
    std::swap(h_page_table[i - 1u], h_page_table[j]);
  }

  const size_t kv_elems = size_t(num_pages) * QSA_KV_HEADS * QSA_PAGE_TOKENS * D;
  const size_t scale_elems = size_t(num_pages) * QSA_KV_HEADS * QSA_PAGE_TOKENS;
  const size_t q_elems = size_t(num_tiles) * QSA_KV_HEADS * M * D;

  id<MTLBuffer> buf_q = ctx.alloc(q_elems * sizeof(uint16_t));
  id<MTLBuffer> buf_kp = ctx.alloc(kv_elems * sizeof(int8_t));
  id<MTLBuffer> buf_vp = ctx.alloc(kv_elems * sizeof(int8_t));
  id<MTLBuffer> buf_ks = ctx.alloc(scale_elems * sizeof(float));
  id<MTLBuffer> buf_vs = ctx.alloc(scale_elems * sizeof(float));
  id<MTLBuffer> buf_pt = ctx.alloc(num_pages * sizeof(uint32_t));
  std::memcpy(buf_pt.contents, h_page_table.data(), num_pages * sizeof(uint32_t));

  auto *q_ptr = static_cast<uint16_t *>(buf_q.contents);
  for (size_t i = 0; i < q_elems; ++i)
    q_ptr[i] = f32_to_bf16(rng.normal(0.5f));

  if (test_edge_rows) {
    // Fused row 0 of tile 0, kv_head 0: exact all-zero query row.
    for (uint32_t d = 0; d < D; ++d) q_ptr[d] = f32_to_bf16(0.0f);
    // Fused row 1 of tile 0, kv_head 0: contains NaN.
    q_ptr[D + 17] = f32_to_bf16(NAN);
    // Fused row 2 of tile 0, kv_head 0: contains +Inf.
    q_ptr[2 * D + 99] = f32_to_bf16(INFINITY);
  }

  auto *kp = static_cast<int8_t *>(buf_kp.contents);
  auto *vp = static_cast<int8_t *>(buf_vp.contents);
  auto *ks = static_cast<float *>(buf_ks.contents);
  auto *vs = static_cast<float *>(buf_vs.contents);

  std::vector<float> tmp_k(D), tmp_v(D);
  for (uint32_t lp = 0; lp < num_pages; ++lp) {
    const uint32_t pp = h_page_table[lp];
    for (uint32_t h = 0; h < QSA_KV_HEADS; ++h) {
      for (uint32_t t = 0; t < QSA_PAGE_TOKENS; ++t) {
        const uint32_t global_tok = lp * QSA_PAGE_TOKENS + t;
        const float k_amp = growing_maxima ? (0.3f + 4.0f * float(global_tok) / float(std::max(total_tokens, 1u))) : 0.5f;
        for (uint32_t d = 0; d < D; ++d) {
          tmp_k[d] = growing_maxima ? (k_amp * (0.25f + 0.1f * rng.normal(1.0f))) : rng.normal(k_amp);
          tmp_v[d] = rng.normal(0.7f);
        }
        const size_t v_off = (size_t(pp) * QSA_KV_HEADS + h) * QSA_PAGE_TOKENS * D + size_t(t) * D;
        const size_t s_off = (size_t(pp) * QSA_KV_HEADS + h) * QSA_PAGE_TOKENS + t;
        quantize_token_int8(tmp_k.data(), kp + v_off, ks + s_off, D);
        quantize_token_int8(tmp_v.data(), vp + v_off, vs + s_off, D);
      }
    }
  }

  // Build synthetic sparse block lists if requested (up to ~600 blocks/tile with varying row masks).
  const uint32_t max_list_entries = std::max(total_blocks, 64u);
  id<MTLBuffer> buf_lists = ctx.alloc(size_t(num_tiles) * max_list_entries * sizeof(uint32_t));
  id<MTLBuffer> buf_counts = ctx.alloc(num_tiles * sizeof(uint32_t));
  auto *lists_ptr = static_cast<uint32_t *>(buf_lists.contents);
  auto *counts_ptr = static_cast<uint32_t *>(buf_counts.contents);

  if (has_block_lists) {
    for (uint32_t tile = 0; tile < num_tiles; ++tile) {
      const uint32_t active = std::min(QSA_ROWS_PER_TILE, total_rows - tile * QSA_ROWS_PER_TILE);
      const uint32_t hist_b =
          (first_position + tile * QSA_ROWS_PER_TILE + active + QSA_BLOCK_TOKENS - 1u) / QSA_BLOCK_TOKENS;
      uint32_t cnt = 0;
      const uint32_t stride_b = std::max(1u, hist_b / 520u);
      for (uint32_t b = 0; b < hist_b; ++b) {
        bool keep = (b + 4u >= hist_b) || ((b % stride_b) == 0u);
        if (!keep) continue;
        uint32_t row_mask = uint32_t(rng.next_u64()) & ((1u << active) - 1u);
        if (b + 4u >= hist_b) row_mask = (1u << active) - 1u;  // ensure tail tokens attend
        if (row_mask == 0u) row_mask = 1u;
        lists_ptr[size_t(tile) * max_list_entries + cnt++] = (b << QSA_BLOCK_ROW_BITS) | row_mask;
      }
      counts_ptr[tile] = cnt;
    }
  } else {
    for (uint32_t tile = 0; tile < num_tiles; ++tile) counts_ptr[tile] = 0u;
  }

  const size_t total_slots = size_t(num_tiles) * QSA_KV_HEADS * splits;
  id<MTLBuffer> buf_partials = ctx.alloc(total_slots * M * D * sizeof(float));
  id<MTLBuffer> buf_stats = ctx.alloc(total_slots * M * 2u * sizeof(float));
  id<MTLBuffer> buf_out_scalar = ctx.alloc(q_elems * sizeof(uint16_t));
  id<MTLBuffer> buf_out_vec = ctx.alloc(q_elems * sizeof(uint16_t));
  id<MTLBuffer> buf_out_q8q = ctx.alloc(q_elems * sizeof(uint16_t));

  id<MTLComputePipelineState> pso_scalar = (G == 8u) ? ctx.attn_q8_scalar_g8 : ctx.attn_q8_scalar_g12;
  id<MTLComputePipelineState> pso_vec = (G == 8u) ? ctx.attn_q8_vec_g8 : ctx.attn_q8_vec_g12;
  id<MTLComputePipelineState> pso_q8q = (G == 8u) ? ctx.attn_q8q_g8 : ctx.attn_q8q_g12;
  id<MTLComputePipelineState> pso_red = (G == 8u) ? ctx.reduce_g8 : ctx.reduce_g12;

  auto run_variant = [&](id<MTLComputePipelineState> pso, id<MTLBuffer> dst) {
    id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    encode_sparse_attention(enc, pso, pso_red, G, buf_q, buf_kp, buf_vp, buf_ks, buf_vs, buf_pt,
                            buf_lists, buf_counts, buf_partials, buf_stats, dst, first_position,
                            total_rows, splits, max_list_entries, has_block_lists);
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    check(cb.status == MTLCommandBufferStatusCompleted, "Metal command buffer completed");
  };

  run_variant(pso_scalar, buf_out_scalar);
  run_variant(pso_vec, buf_out_vec);
  run_variant(pso_q8q, buf_out_q8q);

  const auto *out_scalar = static_cast<const uint16_t *>(buf_out_scalar.contents);
  const auto *out_vec = static_cast<const uint16_t *>(buf_out_vec.contents);
  const auto *out_q8q = static_cast<const uint16_t *>(buf_out_q8q.contents);

  // 1. Vectorized softmax must be 100% bit-for-bit identical to scalar softmax!
  size_t bit_mismatches = 0;
  for (size_t i = 0; i < q_elems; ++i) {
    const float a = bf16_to_f32(out_scalar[i]);
    const float b = bf16_to_f32(out_vec[i]);
    if (std::isnan(a) && std::isnan(b)) continue;
    if (out_scalar[i] != out_vec[i]) ++bit_mismatches;
  }
  check(bit_mismatches == 0, "q8_vec is bit-for-bit identical to q8_scalar");

  // 2. Compare against FP64 CPU oracle.
  std::vector<double> ref = cpu_sparse_attention_oracle(
      G, total_rows, first_position, q_ptr, kp, vp, ks, vs, h_page_table.data(),
      lists_ptr, counts_ptr, max_list_entries, has_block_lists);

  if (test_edge_rows) {
    // Check row 0 (zero query -> finite uniform attention), row 1 (NaN -> NaN), row 2 (+Inf -> NaN),
    // and row 3+ (normal -> finite high cosine).
    bool row0_ok = true, row1_nan_q8 = true, row1_nan_q8q = true, row2_nan_q8q = true;
    for (uint32_t d = 0; d < D; ++d) {
      if (!std::isfinite(bf16_to_f32(out_q8q[d])) ||
          std::abs(double(bf16_to_f32(out_q8q[d])) - ref[d]) > 0.05) {
        row0_ok = false;
      }
      if (!std::isnan(bf16_to_f32(out_vec[D + d]))) row1_nan_q8 = false;
      if (!std::isnan(bf16_to_f32(out_q8q[D + d]))) row1_nan_q8q = false;
      if (!std::isnan(bf16_to_f32(out_q8q[2 * D + d]))) row2_nan_q8q = false;
    }
    check(row0_ok, "zero query row matches FP64 oracle");
    check(row1_nan_q8 && row1_nan_q8q, "NaN query row propagates NaN cleanly in q8 & q8q");
    check(row2_nan_q8q, "+Inf query row propagates NaN cleanly in q8q");

    const size_t tail_off = 3u * D;
    auto st_vec = compare_bf16_vs_f64(out_vec + tail_off, ref.data() + tail_off, q_elems - tail_off);
    auto st_q8q = compare_bf16_vs_f64(out_q8q + tail_off, ref.data() + tail_off, q_elems - tail_off);
    check(st_vec.cosine >= 0.9999, "edge neighbor rows q8_vec cosine >= 0.9999");
    check(st_q8q.cosine >= 0.9997, "edge neighbor rows q8q cosine >= 0.9997");
    std::printf("  [PASS] %-34s | bit_diff(vec)=%zu | q8_cos=%.6f | q8q_cos=%.6f | edge_NaN=OK\n",
                label, bit_mismatches, st_vec.cosine, st_q8q.cosine);
  } else {
    auto st_vec = compare_bf16_vs_f64(out_vec, ref.data(), q_elems);
    auto st_q8q = compare_bf16_vs_f64(out_q8q, ref.data(), q_elems);
    check(st_vec.cosine >= 0.9999, "q8_vec cosine vs FP64 >= 0.9999");
    check(st_q8q.cosine >= 0.9997, "q8q cosine vs FP64 >= 0.9997");
    std::printf("  [PASS] %-34s | bit_diff(vec)=%zu | q8_cos=%.6f (rel=%.4f) | q8q_cos=%.6f (rel=%.4f)\n",
                label, bit_mismatches, st_vec.cosine, st_vec.rel_l2, st_q8q.cosine, st_q8q.rel_l2);
  }
}

// ============================================================================
// FP64 CPU Oracle: Block Indexer Select & Tile-Union Block Lists
// ============================================================================
std::vector<uint32_t> cpu_select_row_oracle(const float *scores,
                                            uint32_t complete,
                                            uint32_t mask_words,
                                            uint32_t top_blocks) {
  const uint32_t words = std::min(mask_words, (complete + QSA_TILE_SLACK) / 32u + 1u);
  std::vector<uint32_t> bits(words, 0u);
  if (complete <= top_blocks) {
    for (uint32_t b = 0; b <= complete; ++b) bits[b / 32u] |= 1u << (b % 32u);
    return bits;
  }
  std::vector<uint32_t> order(complete);
  std::iota(order.begin(), order.end(), 0u);
  // Higher score first; ties broken deterministically toward earlier block index.
  std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
    uint32_t ua = 0, ub = 0;
    std::memcpy(&ua, &scores[a], sizeof(ua));
    std::memcpy(&ub, &scores[b], sizeof(ub));
    return ua > ub;
  });
  for (uint32_t i = 0; i < top_blocks; ++i) {
    const uint32_t b = order[i];
    bits[b / 32u] |= 1u << (b % 32u);
  }
  bits[complete / 32u] |= 1u << (complete % 32u);  // causal tail block
  return bits;
}

void run_indexer_case(const MetalContext &ctx,
                      const char *label,
                      uint32_t first_position,
                      uint32_t total_rows,
                      bool is_verify,
                      bool check_cpu_scores,
                      uint64_t seed) {
  SplitMix64 rng(seed);
  const uint32_t max_blocks = (first_position + total_rows) / QSA_BLOCK_TOKENS;
  const uint32_t num_pages = (max_blocks + QSA_PAGE_BLOCKS - 1u) / QSA_PAGE_BLOCKS + 1u;
  const uint32_t score_stride = ((max_blocks + 3u) / 4u) * 4u;
  const uint32_t mask_words = (max_blocks + QSA_TILE_SLACK) / 32u + 2u;

  std::vector<uint32_t> h_page_table(num_pages);
  std::iota(h_page_table.begin(), h_page_table.end(), 0u);
  for (uint32_t i = num_pages; i > 1u; --i) {
    uint32_t j = uint32_t(rng.next_u64() % i);
    std::swap(h_page_table[i - 1u], h_page_table[j]);
  }

  const size_t q_elems = size_t(total_rows) * QSA_INDEXER_HEADS * QSA_INDEXER_DIM;
  const size_t k_elems = size_t(num_pages) * QSA_PAGE_BLOCKS * QSA_INDEXER_DIM;
  const uint32_t score_rows_cap = std::min(total_rows, 256u);

  id<MTLBuffer> buf_q = ctx.alloc(q_elems * sizeof(uint16_t));
  id<MTLBuffer> buf_k = ctx.alloc(k_elems * sizeof(uint16_t));
  id<MTLBuffer> buf_pt = ctx.alloc(num_pages * sizeof(uint32_t));
  id<MTLBuffer> buf_scores_base = ctx.alloc(size_t(score_rows_cap) * score_stride * sizeof(float));
  id<MTLBuffer> buf_scores_opt = ctx.alloc(size_t(score_rows_cap) * score_stride * sizeof(float));
  id<MTLBuffer> buf_bits_base = ctx.alloc(size_t(total_rows) * mask_words * sizeof(uint32_t));
  id<MTLBuffer> buf_bits_opt = ctx.alloc(size_t(total_rows) * mask_words * sizeof(uint32_t));
  std::memset(buf_bits_base.contents, 0, size_t(total_rows) * mask_words * sizeof(uint32_t));
  std::memset(buf_bits_opt.contents, 0, size_t(total_rows) * mask_words * sizeof(uint32_t));
  std::memcpy(buf_pt.contents, h_page_table.data(), num_pages * sizeof(uint32_t));

  auto *q_ptr = static_cast<uint16_t *>(buf_q.contents);
  auto *k_ptr = static_cast<uint16_t *>(buf_k.contents);
  for (size_t i = 0; i < q_elems; ++i) q_ptr[i] = f32_to_bf16(rng.normal(0.5f));
  for (size_t i = 0; i < k_elems; ++i) k_ptr[i] = f32_to_bf16(rng.normal(0.5f));

  // Run baseline & optimized indexer.
  {
    id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    encode_indexer_baseline(enc, ctx, buf_q, buf_k, buf_pt, buf_scores_base, buf_bits_base,
                            first_position, total_rows, score_stride, mask_words, QSA_TOP_BLOCKS,
                            score_rows_cap);
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    check(cb.status == MTLCommandBufferStatusCompleted, "baseline indexer completed");
  }
  {
    id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    encode_indexer_optimized(enc, ctx, buf_q, buf_k, buf_pt, buf_scores_opt, buf_bits_opt,
                             first_position, total_rows, score_stride, mask_words, QSA_TOP_BLOCKS,
                             score_rows_cap, is_verify);
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    check(cb.status == MTLCommandBufferStatusCompleted, "optimized indexer completed");
  }

  const auto *bits_base = static_cast<const uint32_t *>(buf_bits_base.contents);
  const auto *bits_opt = static_cast<const uint32_t *>(buf_bits_opt.contents);
  size_t bitmap_mismatches = 0;
  for (uint32_t r = 0; r < total_rows; ++r) {
    const uint32_t comp = (first_position + r + 1u) / QSA_BLOCK_TOKENS;
    const uint32_t w_cnt = std::min(mask_words, (comp + QSA_TILE_SLACK) / 32u + 1u);
    for (uint32_t w = 0; w < w_cnt; ++w) {
      if (bits_base[size_t(r) * mask_words + w] != bits_opt[size_t(r) * mask_words + w]) {
        ++bitmap_mismatches;
      }
    }
  }
  check(bitmap_mismatches == 0, "optimized indexer bitmap is 100% bit-exact with baseline");

  double max_score_err = 0.0;
  if (check_cpu_scores && total_rows <= score_rows_cap) {
    // Verify sampled rows' GPU scores against FP64 CPU reference AND verify GPU select bitmap vs CPU oracle.
    const auto *gpu_scores = static_cast<const float *>(buf_scores_opt.contents);
    const uint32_t check_rows = std::min(total_rows, 4u);
    for (uint32_t r = 0; r < check_rows; ++r) {
      const uint32_t comp = (first_position + r + 1u) / QSA_BLOCK_TOKENS;
      if (comp <= QSA_TOP_BLOCKS) continue;
      for (uint32_t b = 0; b < comp; b += std::max(1u, comp / 128u)) {
        const uint32_t pp = h_page_table[b / QSA_PAGE_BLOCKS];
        const uint16_t *kv = k_ptr + (size_t(pp) * QSA_PAGE_BLOCKS + (b % QSA_PAGE_BLOCKS)) * QSA_INDEXER_DIM;
        double sum = 0.0;
        for (uint32_t h = 0; h < QSA_INDEXER_HEADS; ++h) {
          const uint16_t *qv = q_ptr + (size_t(r) * QSA_INDEXER_HEADS + h) * QSA_INDEXER_DIM;
          double dot = 0.0;
          for (uint32_t d = 0; d < QSA_INDEXER_DIM; ++d)
            dot += double(bf16_to_f32(qv[d])) * double(bf16_to_f32(kv[d]));
          if (dot > 0.0) sum += dot;
        }
        const double ref_s = sum / std::sqrt(double(QSA_INDEXER_DIM));
        max_score_err = std::max(max_score_err, std::abs(double(gpu_scores[size_t(r) * score_stride + b]) - ref_s));
      }
      auto ref_bits = cpu_select_row_oracle(gpu_scores + size_t(r) * score_stride, comp, mask_words, QSA_TOP_BLOCKS);
      for (size_t w = 0; w < ref_bits.size(); ++w) {
        if (bits_opt[size_t(r) * mask_words + w] != ref_bits[w]) ++bitmap_mismatches;
      }
    }
    check(max_score_err < 1e-4, "indexer GPU score matches FP64 CPU reference within 1e-4");
    check(bitmap_mismatches == 0, "indexer GPU select bitmap matches FP64 CPU oracle bit-for-bit");
  }

  // Also test tile-union block-list compaction against CPU oracle.
  const uint32_t num_tiles = (total_rows + QSA_ROWS_PER_TILE - 1u) / QSA_ROWS_PER_TILE;
  const uint32_t max_entries = std::min(max_blocks + 2u, QSA_TOP_BLOCKS * QSA_ROWS_PER_TILE + 16u);
  id<MTLBuffer> buf_lists = ctx.alloc(size_t(num_tiles) * max_entries * sizeof(uint32_t));
  id<MTLBuffer> buf_counts = ctx.alloc(num_tiles * sizeof(uint32_t));
  {
    id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    encode_block_lists(enc, ctx, buf_bits_opt, buf_lists, buf_counts, first_position, total_rows,
                       mask_words, max_entries);
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    check(cb.status == MTLCommandBufferStatusCompleted, "block_lists completed");
  }

  const auto *gpu_lists = static_cast<const uint32_t *>(buf_lists.contents);
  const auto *gpu_counts = static_cast<const uint32_t *>(buf_counts.contents);
  size_t list_mismatches = 0;
  for (uint32_t tile = 0; tile < num_tiles; ++tile) {
    const uint32_t row0 = tile * QSA_ROWS_PER_TILE;
    const uint32_t active = std::min(QSA_ROWS_PER_TILE, total_rows - row0);
    const uint32_t total_b = (first_position + row0 + active) / QSA_BLOCK_TOKENS + 1u;
    std::vector<uint32_t> expected;
    for (uint32_t b = 0; b < total_b; ++b) {
      uint32_t rm = 0u;
      for (uint32_t r = 0; r < active; ++r) {
        if ((bits_opt[size_t(row0 + r) * mask_words + (b / 32u)] >> (b % 32u)) & 1u)
          rm |= 1u << r;
      }
      if (rm) expected.push_back((b << QSA_BLOCK_ROW_BITS) | rm);
    }
    if (gpu_counts[tile] != expected.size()) {
      ++list_mismatches;
    } else if (!expected.empty() &&
               std::memcmp(gpu_lists + size_t(tile) * max_entries, expected.data(),
                           expected.size() * sizeof(uint32_t)) != 0) {
      ++list_mismatches;
    }
  }
  check(list_mismatches == 0, "tile-union block lists match CPU oracle bit-for-bit");

  const uint64_t digest = fnv1a64(bits_opt, size_t(total_rows) * mask_words * sizeof(uint32_t));
  std::printf("  [PASS] %-34s | bit_diff=%zu | list_diff=%zu | score_err=%.2e | digest=%016llx\n",
              label, bitmap_mismatches, list_mismatches, max_score_err, (unsigned long long)digest);
}

// ============================================================================
// Adversarial Select Stress Tests: Exact Ties, Bin0 Overflow (>1920), Small
// ============================================================================
void run_select_stress_tests(const MetalContext &ctx) {
  const uint32_t rows = 4u;
  const uint32_t complete = 16384u;
  const uint32_t score_stride = complete;
  const uint32_t mask_words = (complete + QSA_TILE_SLACK) / 32u + 2u;

  id<MTLBuffer> buf_scores = ctx.alloc(size_t(rows) * score_stride * sizeof(float));
  id<MTLBuffer> buf_bits_naive = ctx.alloc(size_t(rows) * mask_words * sizeof(uint32_t));
  id<MTLBuffer> buf_bits_2pass = ctx.alloc(size_t(rows) * mask_words * sizeof(uint32_t));
  std::memset(buf_bits_naive.contents, 0, size_t(rows) * mask_words * sizeof(uint32_t));
  std::memset(buf_bits_2pass.contents, 0, size_t(rows) * mask_words * sizeof(uint32_t));

  auto *s = static_cast<float *>(buf_scores.contents);
  SplitMix64 rng(0x1337beefULL);

  // Row 0: Exact tie at rank 512 (400 blocks above, 250 blocks tied at exact score 2.5f).
  for (uint32_t b = 0; b < complete; ++b) s[0 * score_stride + b] = std::abs(rng.uniform(1.0f));
  for (uint32_t i = 0; i < 400u; ++i) s[0 * score_stride + ((i * 37u) % complete)] = 4.0f + float(i) * 1e-3f;
  for (uint32_t i = 0; i < 250u; ++i) {
    uint32_t idx = (i * 53u + 11u) % complete;
    if (s[0 * score_stride + idx] < 3.0f) s[0 * score_stride + idx] = 2.5f;
  }

  // Row 1: Bin0 overflow (> 1920 candidates in exact same top-12-bit bin, all distinct floats!).
  for (uint32_t b = 0; b < complete; ++b) s[1 * score_stride + b] = 0.25f;
  uint32_t base_bits = 0x40000000u;  // 2.0f; top 12 bits below sign are identical for base_bits + [0..4095]
  for (uint32_t i = 0; i < 3200u; ++i) {
    uint32_t u = base_bits + ((i * 7919u) & 0x7ffffu);
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    s[1 * score_stride + ((i * 5u + 3u) % complete)] = f;
  }

  // Row 2: All identical zeros (worst-case global tie -> must select blocks 0..511 + tail).
  for (uint32_t b = 0; b < complete; ++b) s[2 * score_stride + b] = 0.0f;

  // Row 3: Exact boundary `all == true` on Pass 1 (512 blocks strictly in top bins, rest lower).
  for (uint32_t b = 0; b < complete; ++b) s[3 * score_stride + b] = 0.1f + std::abs(rng.uniform(0.05f));
  for (uint32_t i = 0; i < QSA_TOP_BLOCKS; ++i) s[3 * score_stride + i * 29u + 7u] = 10.0f + float(i) * 0.01f;

  QsaIndexerSelectParams sel{};
  sel.first_position = complete * QSA_BLOCK_TOKENS;
  sel.row_offset = 0;
  sel.rows = rows;
  sel.score_stride = score_stride;
  sel.mask_words = mask_words;
  sel.top_blocks = QSA_TOP_BLOCKS;
  sel.history_blocks = complete;

  auto run_sel = [&](id<MTLComputePipelineState> pso, id<MTLBuffer> dst) {
    id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pso];
    [enc setBuffer:buf_scores offset:0 atIndex:0];
    [enc setBuffer:dst offset:0 atIndex:1];
    [enc setBytes:&sel length:sizeof(sel) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(QSA_SELECT_THREADS, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    check(cb.status == MTLCommandBufferStatusCompleted, "stress select completed");
  };

  run_sel(ctx.idx_select_naive, buf_bits_naive);
  run_sel(ctx.idx_select_2pass, buf_bits_2pass);

  const auto *bn = static_cast<const uint32_t *>(buf_bits_naive.contents);
  const auto *b2 = static_cast<const uint32_t *>(buf_bits_2pass.contents);
  const char *names[4] = {"exact_tie_rank512", "bin0_overflow_3200", "all_zeros_global_tie", "pass1_exact_all"};
  for (uint32_t r = 0; r < rows; ++r) {
    auto ref = cpu_select_row_oracle(s + size_t(r) * score_stride, complete, mask_words, QSA_TOP_BLOCKS);
    size_t diff_ref = 0, diff_naive = 0;
    for (size_t w = 0; w < ref.size(); ++w) {
      if (b2[size_t(r) * mask_words + w] != ref[w]) ++diff_ref;
      if (b2[size_t(r) * mask_words + w] != bn[size_t(r) * mask_words + w]) ++diff_naive;
    }
    check(diff_ref == 0 && diff_naive == 0, "stress select matches CPU oracle & naive bit-for-bit");
    std::printf("  [PASS] stress:%-27s | diff_cpu=%zu | diff_naive=%zu\n", names[r], diff_ref, diff_naive);
  }
}

}  // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    const char *metallib_path = (argc > 1) ? argv[1] : "build/zen_qsa.metallib";
    MetalContext ctx;
    ctx.init(metallib_path);
    std::printf("=== ZenQSA-Metal Verification Suite ===\n");
    ctx.print_device_banner();

    std::printf("\n[1/3] Sparse Attention FP64 Oracle & q8_vec Bit-Exactness\n");
    run_sparse_attention_case(ctx, "GQA-8  dense causal R=13 s=4",   8u,  200u,  13u, 4u, false, false, false, 101);
    run_sparse_attention_case(ctx, "GQA-12 dense causal R=13 s=4",  12u,  200u,  13u, 4u, false, false, false, 102);
    run_sparse_attention_case(ctx, "GQA-8  sparse QSA h=8K R=16 s=8", 8u, 8192u, 16u, 8u, true,  false, false, 103);
    run_sparse_attention_case(ctx, "GQA-12 sparse QSA h=8K R=16 s=8",12u, 8192u, 16u, 8u, true,  false, false, 104);
    run_sparse_attention_case(ctx, "GQA-8  growing maxima R=8 s=4",   8u, 1024u,  8u, 4u, false, true,  false, 105);
    run_sparse_attention_case(ctx, "GQA-12 growing maxima R=8 s=4",  12u, 1024u,  8u, 4u, false, true,  false, 106);
    run_sparse_attention_case(ctx, "GQA-8  edge zero/NaN/Inf rows",   8u,  512u,  8u, 2u, false, false, true,  107);
    run_sparse_attention_case(ctx, "GQA-12 edge zero/NaN/Inf rows",  12u,  512u,  8u, 2u, false, false, true,  108);

    std::printf("\n[2/3] Block Indexer Score/Select/BlockList FP64 Oracle & Bit-Exactness\n");
    run_indexer_case(ctx, "prefill small  h=1K   R=16",     1000u,  16u, false, true,  200);
    run_indexer_case(ctx, "prefill tiled  h=8K   R=128",    8192u, 128u, false, true,  201);
    run_indexer_case(ctx, "prefill ragged h=16K  R=37",    16384u,  37u, false, true,  202);
    run_indexer_case(ctx, "verify8  full  h=32K  R=8",     32768u,   8u, true,  true,  203);
    run_indexer_case(ctx, "verify16 full  h=32K  R=16",    32768u,  16u, true,  true,  204);
    run_indexer_case(ctx, "verify16 rag   h=32K  R=11",    32768u,  11u, true,  true,  205);
    run_indexer_case(ctx, "prefill 128K   h=131K R=64",   131072u,  64u, false, false, 206);

    std::printf("\n[3/3] 2-Pass 12-Bit Radix Select Adversarial Stress Tests\n");
    run_select_stress_tests(ctx);

    if (g_failures == 0) {
      std::printf("\nALL TESTS PASSED (0 failures).\n");
      return 0;
    }
    std::fprintf(stderr, "\nTESTS FAILED (%d failures).\n", g_failures);
    return 1;
  }
}
