// ZenQSA-Metal — Shared Objective-C++ / Metal 4 Host Helpers
// Copyright (c) 2026 ZenCompute Contributors
// Licensed under the Apache License, Version 2.0.

#pragma once

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "qsa_types.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace zenqsa {

inline float bf16_to_f32(uint16_t h) {
  uint32_t u = uint32_t(h) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

inline uint16_t f32_to_bf16(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  if ((u & 0x7f800000u) == 0x7f800000u) {
    // Preserve NaN / Inf cleanly.
    if (u & 0x007fffffu) return uint16_t((u >> 16) | 0x0040u);
    return uint16_t(u >> 16);
  }
  uint32_t rounding_bias = 0x7fffu + ((u >> 16) & 1u);
  return uint16_t((u + rounding_bias) >> 16);
}

struct SplitMix64 {
  uint64_t state;
  explicit SplitMix64(uint64_t seed = 0x9e3779b97f4a7c15ULL) : state(seed) {}
  uint64_t next_u64() {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  // Uniform in [-1, 1]
  float uniform(float scale = 1.0f) {
    int32_t s = int32_t(next_u64() >> 40) - (1 << 23);
    return (float(s) / float(1 << 23)) * scale;
  }
  // Approximate Gaussian via sum of 4 uniforms (mean 0, std ~ 1)
  float normal(float stddev = 1.0f) {
    float s = uniform() + uniform() + uniform() + uniform();
    return s * (stddev * 0.8660254f);
  }
};

inline uint64_t fnv1a64(const void *data, size_t bytes) {
  const auto *p = static_cast<const uint8_t *>(data);
  uint64_t h = 14695981039346656037ULL;
  for (size_t i = 0; i < bytes; ++i) {
    h ^= p[i];
    h *= 1099511628211ULL;
  }
  return h;
}

inline uint32_t qsa_split_entries_host(uint32_t count, uint32_t splits) {
  const uint32_t units = (count + QSA_PARTITION_BLOCKS - 1u) / QSA_PARTITION_BLOCKS;
  const uint32_t used = std::clamp(
      std::max((count + QSA_SPLIT_BLOCKS - 1u) / QSA_SPLIT_BLOCKS,
               std::min(QSA_MIN_SPLITS, units)),
      1u, splits);
  const uint32_t share = (count + used - 1u) / used;
  return ((share + QSA_PARTITION_BLOCKS - 1u) / QSA_PARTITION_BLOCKS) * QSA_PARTITION_BLOCKS;
}

inline uint32_t choose_sparse_splits(uint32_t num_tiles, uint32_t max_blocks) {
  // Spread across splits when tile count is small (verify / short prefill),
  // keep splits compact for large prefill chunks.
  uint32_t tile_heads = num_tiles * QSA_KV_HEADS;
  if (tile_heads >= 64u) return 1u;
  uint32_t target = std::clamp(64u / std::max(tile_heads, 1u), 1u, 16u);
  uint32_t max_useful = std::max(1u, (max_blocks + QSA_PARTITION_BLOCKS - 1u) / QSA_PARTITION_BLOCKS);
  return std::min(target, max_useful);
}

struct MetalContext {
  id<MTLDevice> device = nil;
  id<MTLCommandQueue> queue = nil;
  id<MTLLibrary> library = nil;
  bool supports_apple10 = false;
  bool supports_apple9 = false;

  // Sparse attention pipelines
  id<MTLComputePipelineState> attn_q8_scalar_g8 = nil;
  id<MTLComputePipelineState> attn_q8_vec_g8 = nil;
  id<MTLComputePipelineState> attn_q8q_g8 = nil;
  id<MTLComputePipelineState> reduce_g8 = nil;

  id<MTLComputePipelineState> attn_q8_scalar_g12 = nil;
  id<MTLComputePipelineState> attn_q8_vec_g12 = nil;
  id<MTLComputePipelineState> attn_q8q_g12 = nil;
  id<MTLComputePipelineState> reduce_g12 = nil;

  // Block indexer pipelines
  id<MTLComputePipelineState> idx_score_naive = nil;
  id<MTLComputePipelineState> idx_score_tiled64 = nil;
  id<MTLComputePipelineState> idx_score_verify8 = nil;
  id<MTLComputePipelineState> idx_score_verify16 = nil;
  id<MTLComputePipelineState> idx_select_naive = nil;
  id<MTLComputePipelineState> idx_select_2pass = nil;
  id<MTLComputePipelineState> build_block_lists = nil;

  id<MTLComputePipelineState> load_pipeline(const char *name) {
    NSString *fn_name = [NSString stringWithUTF8String:name];
    id<MTLFunction> fn = [library newFunctionWithName:fn_name];
    if (!fn) {
      std::fprintf(stderr, "ERROR: Metal function '%s' not found in metallib\n", name);
      std::exit(1);
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
    if (!pso || err) {
      std::fprintf(stderr, "ERROR: Failed to compile pipeline '%s': %s\n", name,
                   err ? err.localizedDescription.UTF8String : "unknown");
      std::exit(1);
    }
    return pso;
  }

  void init(const char *metallib_path) {
    device = MTLCreateSystemDefaultDevice();
    if (!device) {
      std::fprintf(stderr, "ERROR: No Metal GPU device available.\n");
      std::exit(1);
    }
    supports_apple9 = [device supportsFamily:MTLGPUFamilyApple9];
#ifdef __MAC_26_0
    if (@available(macOS 26.0, *)) {
      supports_apple10 = [device supportsFamily:MTLGPUFamilyApple10];
    }
#endif
    queue = [device newCommandQueue];
    if (!queue) {
      std::fprintf(stderr, "ERROR: Failed to create MTLCommandQueue.\n");
      std::exit(1);
    }

    NSError *err = nil;
    NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:metallib_path]];
    library = [device newLibraryWithURL:url error:&err];
    if (!library || err) {
      std::fprintf(stderr, "ERROR: Failed to load metallib '%s': %s\n", metallib_path,
                   err ? err.localizedDescription.UTF8String : "unknown");
      std::exit(1);
    }

    attn_q8_scalar_g8 = load_pipeline("qsa_sparse_attn_q8_scalar_g8");
    attn_q8_vec_g8 = load_pipeline("qsa_sparse_attn_q8_vec_g8");
    attn_q8q_g8 = load_pipeline("qsa_sparse_attn_q8q_g8");
    reduce_g8 = load_pipeline("qsa_sparse_reduce_g8");

    attn_q8_scalar_g12 = load_pipeline("qsa_sparse_attn_q8_scalar_g12");
    attn_q8_vec_g12 = load_pipeline("qsa_sparse_attn_q8_vec_g12");
    attn_q8q_g12 = load_pipeline("qsa_sparse_attn_q8q_g12");
    reduce_g12 = load_pipeline("qsa_sparse_reduce_g12");

    idx_score_naive = load_pipeline("qsa_indexer_score_naive");
    idx_score_tiled64 = load_pipeline("qsa_indexer_score_tiled64");
    idx_score_verify8 = load_pipeline("qsa_indexer_score_verify8");
    idx_score_verify16 = load_pipeline("qsa_indexer_score_verify16");
    idx_select_naive = load_pipeline("qsa_indexer_select_naive");
    idx_select_2pass = load_pipeline("qsa_indexer_select_2pass");
    build_block_lists = load_pipeline("qsa_build_block_lists");
  }

  void print_device_banner() const {
    const double mem_gb = double(device.recommendedMaxWorkingSetSize) / (1024.0 * 1024.0 * 1024.0);
    const char *family = supports_apple10 ? "Apple10+ (M5/Metal 4 INT8 MatMul)"
                       : supports_apple9  ? "Apple9 (M3/M4)"
                                          : "Legacy Apple GPU";
    std::printf("Device : %s | Family: %s | MaxWorkingSet: %.1f GiB\n",
                device.name.UTF8String, family, mem_gb);
    std::printf("TGEM   : GQA-8 q8=%lu B, q8q=%lu B | GQA-12 q8=%lu B, q8q=%lu B | "
                "Indexer tiled64=%lu B, verify8=%lu B, verify16=%lu B, select2pass=%lu B\n",
                (unsigned long)attn_q8_vec_g8.staticThreadgroupMemoryLength,
                (unsigned long)attn_q8q_g8.staticThreadgroupMemoryLength,
                (unsigned long)attn_q8_vec_g12.staticThreadgroupMemoryLength,
                (unsigned long)attn_q8q_g12.staticThreadgroupMemoryLength,
                (unsigned long)idx_score_tiled64.staticThreadgroupMemoryLength,
                (unsigned long)idx_score_verify8.staticThreadgroupMemoryLength,
                (unsigned long)idx_score_verify16.staticThreadgroupMemoryLength,
                (unsigned long)idx_select_2pass.staticThreadgroupMemoryLength);
  }

  id<MTLBuffer> alloc(size_t bytes) const {
    id<MTLBuffer> buf = [device newBufferWithLength:std::max<size_t>(bytes, 16)
                                            options:MTLResourceStorageModeShared];
    if (!buf) {
      std::fprintf(stderr, "ERROR: Failed to allocate %.2f MiB Metal buffer\n",
                   double(bytes) / (1024.0 * 1024.0));
      std::exit(1);
    }
    return buf;
  }
};

// Encodes baseline block indexer (8x32 staged-Q naive score + 11-bit multi-pass
// select, 256-row chunks).
inline void encode_indexer_baseline(id<MTLComputeCommandEncoder> enc,
                                    const MetalContext &ctx,
                                    id<MTLBuffer> queries,
                                    id<MTLBuffer> index_pages,
                                    id<MTLBuffer> page_table,
                                    id<MTLBuffer> scores,
                                    id<MTLBuffer> bitmaps,
                                    uint32_t first_position,
                                    uint32_t total_rows,
                                    uint32_t score_stride,
                                    uint32_t mask_words,
                                    uint32_t top_blocks = QSA_TOP_BLOCKS,
                                    uint32_t score_rows_cap = 256u) {
  const uint32_t max_blocks = (first_position + total_rows) / QSA_BLOCK_TOKENS;
  const uint32_t block_tiles = (max_blocks + QSA_SCORE_BLOCKS - 1u) / QSA_SCORE_BLOCKS;

  for (uint32_t offset = 0; offset < total_rows; offset += score_rows_cap) {
    const uint32_t batch = std::min(score_rows_cap, total_rows - offset);
    const uint32_t row_tiles = (batch + QSA_SMALL_ROWS - 1u) / QSA_SMALL_ROWS;

    QsaIndexerScoreParams sp{};
    sp.first_position = first_position;
    sp.row_offset = offset;
    sp.rows = batch;
    sp.score_stride = score_stride;
    sp.top_blocks = top_blocks;
    sp.history_blocks = 0;

    [enc setComputePipelineState:ctx.idx_score_naive];
    [enc setBuffer:queries offset:0 atIndex:0];
    [enc setBuffer:index_pages offset:0 atIndex:1];
    [enc setBuffer:page_table offset:0 atIndex:2];
    [enc setBuffer:scores offset:0 atIndex:3];
    [enc setBytes:&sp length:sizeof(sp) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(std::max(block_tiles, 1u), row_tiles, 1)
        threadsPerThreadgroup:MTLSizeMake(QSA_SCORE_THREADS, 1, 1)];

    QsaIndexerSelectParams sel{};
    sel.first_position = first_position;
    sel.row_offset = offset;
    sel.rows = batch;
    sel.score_stride = score_stride;
    sel.mask_words = mask_words;
    sel.top_blocks = top_blocks;
    sel.history_blocks = 0;

    [enc setComputePipelineState:ctx.idx_select_naive];
    [enc setBuffer:scores offset:0 atIndex:0];
    [enc setBuffer:bitmaps offset:0 atIndex:1];
    [enc setBytes:&sel length:sizeof(sel) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(batch, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(QSA_SELECT_THREADS, 1, 1)];
  }
}

// Encodes optimized block indexer (64-row shared-key tiled score / verify8 /
// verify16 + 12-bit 2-pass fused-ballot select, 32 MiB cache-bounded batches).
inline void encode_indexer_optimized(id<MTLComputeCommandEncoder> enc,
                                     const MetalContext &ctx,
                                     id<MTLBuffer> queries,
                                     id<MTLBuffer> index_pages,
                                     id<MTLBuffer> page_table,
                                     id<MTLBuffer> scores,
                                     id<MTLBuffer> bitmaps,
                                     uint32_t first_position,
                                     uint32_t total_rows,
                                     uint32_t score_stride,
                                     uint32_t mask_words,
                                     uint32_t top_blocks = QSA_TOP_BLOCKS,
                                     uint32_t score_rows_cap = 256u,
                                     bool is_verify = false) {
  const uint32_t max_blocks = (first_position + total_rows) / QSA_BLOCK_TOKENS;
  const uint32_t block_tiles = (max_blocks + QSA_SCORE_BLOCKS - 1u) / QSA_SCORE_BLOCKS;

  constexpr uint32_t kCacheFloats = 8u << 20;  // 32 MiB working set for `scores`
  constexpr uint32_t kMaxSteps = 8u;
  constexpr uint32_t kMinScoreGroups = 256u;  // saturate up to 80-core Ultra GPUs at 32K
  const uint32_t cache_rows = max_blocks
      ? std::max<uint32_t>(QSA_PREFILL_ROWS,
                           (kCacheFloats / max_blocks / QSA_PREFILL_ROWS) * QSA_PREFILL_ROWS)
      : score_rows_cap;
  const uint32_t batch_limit = std::min(score_rows_cap, cache_rows);

  for (uint32_t offset = 0; offset < total_rows; offset += batch_limit) {
    const uint32_t batch = std::min(batch_limit, total_rows - offset);

    QsaIndexerScoreParams sp{};
    sp.first_position = first_position;
    sp.row_offset = offset;
    sp.rows = batch;
    sp.score_stride = score_stride;
    sp.top_blocks = top_blocks;
    sp.history_blocks = 0;

    id<MTLComputePipelineState> score_pso = nil;
    uint32_t tile_rows = QSA_SMALL_ROWS;
    if (!is_verify && (batch % QSA_PREFILL_ROWS) == 0u) {
      score_pso = ctx.idx_score_tiled64;
      tile_rows = QSA_PREFILL_ROWS;
    } else if (batch == QSA_VERIFY_ROWS || (is_verify && batch > QSA_SMALL_ROWS)) {
      score_pso = ctx.idx_score_verify16;
      tile_rows = QSA_VERIFY_ROWS;
    } else {
      score_pso = ctx.idx_score_verify8;
      tile_rows = QSA_SMALL_ROWS;
    }

    const uint32_t row_tiles = (batch + tile_rows - 1u) / tile_rows;
    const uint32_t steps = std::clamp<uint32_t>(
        uint32_t((uint64_t(row_tiles) * block_tiles + kMinScoreGroups - 1u) / kMinScoreGroups),
        1u, kMaxSteps);
    const uint32_t block_groups = block_tiles ? (block_tiles + steps - 1u) / steps : 1u;

    [enc setComputePipelineState:score_pso];
    [enc setBuffer:queries offset:0 atIndex:0];
    [enc setBuffer:index_pages offset:0 atIndex:1];
    [enc setBuffer:page_table offset:0 atIndex:2];
    [enc setBuffer:scores offset:0 atIndex:3];
    [enc setBytes:&sp length:sizeof(sp) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(block_groups, row_tiles, 1)
        threadsPerThreadgroup:MTLSizeMake(QSA_SCORE_THREADS, 1, 1)];

    QsaIndexerSelectParams sel{};
    sel.first_position = first_position;
    sel.row_offset = offset;
    sel.rows = batch;
    sel.score_stride = score_stride;
    sel.mask_words = mask_words;
    sel.top_blocks = top_blocks;
    sel.history_blocks = 0;

    [enc setComputePipelineState:ctx.idx_select_2pass];
    [enc setBuffer:scores offset:0 atIndex:0];
    [enc setBuffer:bitmaps offset:0 atIndex:1];
    [enc setBytes:&sel length:sizeof(sel) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(batch, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(QSA_SELECT_THREADS, 1, 1)];
  }
}

inline void encode_block_lists(id<MTLComputeCommandEncoder> enc,
                               const MetalContext &ctx,
                               id<MTLBuffer> bitmaps,
                               id<MTLBuffer> block_lists,
                               id<MTLBuffer> list_counts,
                               uint32_t first_position,
                               uint32_t total_rows,
                               uint32_t mask_words,
                               uint32_t max_list_entries) {
  const uint32_t num_tiles = (total_rows + QSA_ROWS_PER_TILE - 1u) / QSA_ROWS_PER_TILE;
  QsaBlockListParams bp{};
  bp.total_rows = total_rows;
  bp.first_position = first_position;
  bp.num_tiles = num_tiles;
  bp.mask_words = mask_words;
  bp.max_list_entries = max_list_entries;

  [enc setComputePipelineState:ctx.build_block_lists];
  [enc setBuffer:bitmaps offset:0 atIndex:0];
  [enc setBuffer:block_lists offset:0 atIndex:1];
  [enc setBuffer:list_counts offset:0 atIndex:2];
  [enc setBytes:&bp length:sizeof(bp) atIndex:3];
  [enc dispatchThreadgroups:MTLSizeMake(num_tiles, 1, 1)
      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

inline void encode_sparse_attention(id<MTLComputeCommandEncoder> enc,
                                    id<MTLComputePipelineState> attn_pso,
                                    id<MTLComputePipelineState> reduce_pso,
                                    uint32_t G,
                                    id<MTLBuffer> queries,
                                    id<MTLBuffer> k_pages,
                                    id<MTLBuffer> v_pages,
                                    id<MTLBuffer> k_scales,
                                    id<MTLBuffer> v_scales,
                                    id<MTLBuffer> page_table,
                                    id<MTLBuffer> block_lists,
                                    id<MTLBuffer> list_counts,
                                    id<MTLBuffer> partials,
                                    id<MTLBuffer> statistics,
                                    id<MTLBuffer> output,
                                    uint32_t first_position,
                                    uint32_t total_rows,
                                    uint32_t splits,
                                    uint32_t max_list_entries,
                                    bool has_block_lists) {
  const uint32_t num_tiles = (total_rows + QSA_ROWS_PER_TILE - 1u) / QSA_ROWS_PER_TILE;
  const uint32_t M = QSA_ROWS_PER_TILE * G;

  QsaSparseAttnParams ap{};
  ap.total_rows = total_rows;
  ap.first_position = first_position;
  ap.num_tiles = num_tiles;
  ap.splits = splits;
  ap.max_list_entries = max_list_entries;
  ap.has_block_lists = has_block_lists ? 1u : 0u;

  [enc setComputePipelineState:attn_pso];
  [enc setBuffer:queries offset:0 atIndex:0];
  [enc setBuffer:k_pages offset:0 atIndex:1];
  [enc setBuffer:v_pages offset:0 atIndex:2];
  [enc setBuffer:k_scales offset:0 atIndex:3];
  [enc setBuffer:v_scales offset:0 atIndex:4];
  [enc setBuffer:page_table offset:0 atIndex:5];
  [enc setBuffer:block_lists offset:0 atIndex:6];
  [enc setBuffer:list_counts offset:0 atIndex:7];
  [enc setBuffer:partials offset:0 atIndex:8];
  [enc setBuffer:statistics offset:0 atIndex:9];
  [enc setBytes:&ap length:sizeof(ap) atIndex:10];
  [enc dispatchThreadgroups:MTLSizeMake(splits * QSA_KV_HEADS, num_tiles, 1)
      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

  QsaSparseReduceParams rp{};
  rp.total_rows = total_rows;
  rp.first_position = first_position;
  rp.num_tiles = num_tiles;
  rp.splits = splits;
  rp.has_block_lists = has_block_lists ? 1u : 0u;

  [enc setComputePipelineState:reduce_pso];
  [enc setBuffer:partials offset:0 atIndex:0];
  [enc setBuffer:statistics offset:0 atIndex:1];
  [enc setBuffer:list_counts offset:0 atIndex:2];
  [enc setBuffer:output offset:0 atIndex:3];
  [enc setBytes:&rp length:sizeof(rp) atIndex:4];
  [enc dispatchThreadgroups:MTLSizeMake(M, num_tiles, QSA_KV_HEADS)
      threadsPerThreadgroup:MTLSizeMake(QSA_HEAD_DIM, 1, 1)];
}

}  // namespace zenqsa
