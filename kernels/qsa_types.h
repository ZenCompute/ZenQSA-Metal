// ZenQSA-Metal — Standalone Apple Silicon Metal 4 QSA Kernels
// Copyright (c) 2026 ZenCompute Contributors
// Licensed under the Apache License, Version 2.0.

#pragma once

#ifdef __METAL_VERSION__
#include <metal_stdlib>
using qsa_u32 = uint;
#else
#include <cstdint>
using qsa_u32 = uint32_t;
#endif

// Qwen4 QSA architectural constants (Qwen4-35B-A3B & Qwen3.8-Flash-Next)
#define QSA_BLOCK_TOKENS      4u
#define QSA_PAGE_TOKENS       32u
#define QSA_PAGE_BLOCKS       (QSA_PAGE_TOKENS / QSA_BLOCK_TOKENS)
#define QSA_HEAD_DIM          256u
#define QSA_KV_HEADS          2u
#define QSA_ROWS_PER_TILE     8u
#define QSA_BLOCK_ROW_BITS    8u
#define QSA_NO_ENTRY          0xffffffffu

// Sparse attention split-K and tile parameters
#define QSA_STEP_BLOCKS_INT8  8u
#define QSA_STEP_TOKENS_INT8  (QSA_STEP_BLOCKS_INT8 * QSA_BLOCK_TOKENS)
#define QSA_PARTITION_BLOCKS  8u
#define QSA_SPLIT_BLOCKS      64u
#define QSA_MIN_SPLITS        4u

// Block indexer parameters
#define QSA_INDEXER_DIM       128u
#define QSA_INDEXER_HEADS     4u
#define QSA_TOP_BLOCKS        512u
#define QSA_SCORE_BLOCKS      32u
#define QSA_SCORE_THREADS     256u
#define QSA_PREFILL_ROWS      64u
#define QSA_SMALL_ROWS        8u
#define QSA_VERIFY_ROWS       16u
#define QSA_SELECT_THREADS    256u
#define QSA_TILE_SLACK        8u

struct QsaSparseAttnParams {
  qsa_u32 total_rows;       // Active query rows in this sequence/chunk
  qsa_u32 first_position;   // KV history length before row 0
  qsa_u32 num_tiles;        // ceil(total_rows / QSA_ROWS_PER_TILE)
  qsa_u32 splits;           // Maximum split-K partitions per tile
  qsa_u32 max_list_entries; // Stride (uint32 entries) per tile in block_lists
  qsa_u32 has_block_lists;  // 1 = sparse block_lists, 0 = dense causal history
  qsa_u32 _pad0;
  qsa_u32 _pad1;
};

struct QsaSparseReduceParams {
  qsa_u32 total_rows;
  qsa_u32 first_position;
  qsa_u32 num_tiles;
  qsa_u32 splits;
  qsa_u32 has_block_lists;
  qsa_u32 _pad0;
};

struct QsaIndexerScoreParams {
  qsa_u32 first_position;   // KV history length before row 0 of sequence
  qsa_u32 row_offset;       // Starting row within sequence (for cache-bounded batching)
  qsa_u32 rows;             // Number of rows in this batch
  qsa_u32 score_stride;     // Float stride between rows in `scores` (multiple of 4)
  qsa_u32 top_blocks;       // Top-K complete blocks to retain (default 512)
  qsa_u32 history_blocks;   // Optional explicit complete-block cap (0 = compute from row pos)
  qsa_u32 _pad0;
  qsa_u32 _pad1;
};

struct QsaIndexerSelectParams {
  qsa_u32 first_position;
  qsa_u32 row_offset;
  qsa_u32 rows;
  qsa_u32 score_stride;
  qsa_u32 mask_words;       // uint32 words per row in `bitmaps`
  qsa_u32 top_blocks;       // Top-K complete blocks (default 512)
  qsa_u32 history_blocks;   // Optional explicit complete-block count per row (0 = compute from row pos)
  qsa_u32 _pad0;
};

struct QsaBlockListParams {
  qsa_u32 total_rows;
  qsa_u32 first_position;
  qsa_u32 num_tiles;
  qsa_u32 mask_words;
  qsa_u32 max_list_entries;
  qsa_u32 _pad0;
};
