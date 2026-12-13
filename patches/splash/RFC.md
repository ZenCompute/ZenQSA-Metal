# RFC: End-to-End Qwen4 QSA Acceleration (`q8q` Sparse Attention + Tiled Block Indexer & 2-Pass Select)

## Context

- **Upstream PR:** [incoai/splash#1088](https://github.com/incoai/splash/pull/1088) (`qwen4-qsa-opt` @ `553438b`, commits `6531b0b` + `553438b`)
- **Splash version:** **Splash 1.8.1** `main` at `2589261` (post `#1193` `_halves` verify splits, `#1041`, `#992`, `#1044`, `#1098`)
- **Hardware / OS:** Apple M5 Pro (20-core GPU, 48 GB, macOS 27.2, Metal 4) + independent community validations on 80-core Apple M3 Ultra (512 GB, Apple9) and 16-core Apple M5 Pro (Apple10)
- **Target models:** Qwen4 QSA models — `Qwen4-35B-A3B` (`_kv2_g8_vt`, 16Q/2KV, 10 QSA layers) and `Qwen3.8-Flash-Next` (`_kv2_g12_vt`, 24Q/2KV, 12 QSA layers)

Profiling full QSA layers (`attention-sweep --shapes fn --qsa indexer`) from 8K to 256K on Apple M5 Pro shows two complementary bottlenecks across the QSA pipeline:

1. **Sparse attention (dominant at 8K–131K, $O(1)$ per step):** Dense paged attention (`attention_q8q_split*`) and relative attention (`relative_attention_q8q_*`) already score INT8 KV pages against INT8 queries on Apple10/11, while sparse QSA attention is still gated off by `!sparse` in `PagedAttention::plan`. In addition, `splash_sparse_softmax_lane` uses scalar loads/stores rather than `vec<Score, 4>` / `float4` / `bfloat4`.
2. **QSA Block Indexer (grows $O(N)$ with history, reaching 38–62% of the entire attention layer at 131K–256K):**
   - `block_indexer_score` currently launches one `8 rows × 32 blocks` threadgroup per tile with no block loop (~516K threadgroups at 256K / `R=2048`), reloading queries ~2,000×, keys 256×, and performing 512 page-table lookups per 4 KV pages.
   - `block_indexer_select` reads the full FP32 `scores` buffer 2–4 times from DRAM (and at 256K, `kPrefillScoreRows = 256` makes `scores` 64 MiB, evicting from SLC between `score` and `select`).

## Proposal (Two Clean, Independent Commits)

The prototype is split into two self-contained commits that can be reviewed/merged either together or as stacked PRs:

### Part 1 — INT8-Query (`q8q`) Sparse Attention + Vectorized Softmax (`6531b0b`)
- **`runtime/metal/kernels/common/sparse_attention_tile.h`**:
  - Vectorize `splash_sparse_softmax_lane` to `vec<Score, 4>` / `float4` / `bfloat4` (bit-for-bit identical output on existing `q8` kernels; also speeds up Apple9 M3/M4).
  - Add `bool Int8Queries = false` to `splash_sparse_attention_tile`: quantize queries into the part's disjoint `partials + part * D` slot (supporting both full tiles and 1.8.1's `_halves` verify splits) via `splash_attention_query_codes`, keep per-pass `score_scale` in registers (**+0 B** TGEM), fold the one-time `mem_device` fence into `#1041`'s single pre-loop `load_step_meta(begin)` barrier (zero per-step branch), and run `int8_t × int8_t -> int` `matmul2d`.
- **`runtime/metal/kernels/shared/sparse_attention.metal`**: Compile `attention_q8q_sparse[_located][_halves]_kv2_g{12,8}_vt` via `SPARSE_SPLITS` while cleanly preserving `SplashKvNvfp4` (`#1098`).
- **`runtime/ops/PagedAttention.cpp`**: Remove the `!sparse` special case so sparse INT8 attention shares `calibration.int8QueriesFromPages` (8 pages/split on Apple10/11, `kNever` on Apple9), wiring `locatedSplitPipeline_` with `_halves` identically.

### Part 2 — Tiled 64-Row QSA Block Indexer + 2-Pass 12-Bit Ballot Select (`553438b`, **100% Bit-Exact**)
- **`runtime/metal/kernels/shared/block_indexer.metal`**, **`runtime/ops/BlockIndexer.cpp`**, **`runtime/metal/abi/BlockIndexer.h`**:
  - **64-row key reuse + block loop (`block_indexer_score`)**: Each threadgroup reads `q` directly from device memory across two 32-row (`M = 128`) `matmul2d` passes sharing each staged 32-block key tile (**8× less key DRAM bandwidth**, 24 KiB TGEM), looping over up to 8 consecutive 32-block steps per threadgroup with uniform per-simdgroup page lookup (zero extra barrier) and `float4` ReLU-sum score stores. Odd non-64-multiple tail batches run a dedicated union-aliased 8-row `block_indexer_score_small` (`16 KiB` TGEM).
  - **Separate union-aliased verify kernels (`block_indexer_score_tree` at 16 KiB / `block_indexer_score_tree16` at 24 KiB)**: Adopts `#992`'s union aliasing so `score_tree` stays at 16 KiB (2 TGs/core) and `score_tree16` shrinks from 32 KiB to 24 KiB; full 8-row and 16-row lanes read `q` directly from device memory across multi-step block loops.
  - **80-core occupancy at 32K (`kMinScoreGroups = 256`)**: Keeps up to 80-core Ultra GPUs fully saturated at 32K history while retaining 8-step block loops at 128K–258K.
  - **Cache-bounded batching + 2-pass 12-bit fused-ballot `block_indexer_select`**: Keep each `score -> select` batch within 32 MiB (`8M` floats) and upgrade `indexer_select_row` to a 12-bit (4096-bin) Pass 1 + fused Pass 2 that emits strictly-above bitmap words via `simd_ballot` while gathering `bin0`'s `(score, block)` pairs into TGEM (`<= 1920` candidates), finishing remaining radix passes via zero-loop 1-bin/thread `indexer_fast_threshold` (10-bit on 1024 threads, 8-bit on 256 threads) without Pass 3/4 DRAM reads (exact fallback preserved for ties/overflow, and `#1044` sharded decode select preserved).
  - **100% bit-for-bit identical** output digests across all prefill and verify shapes (8K–258K), benefiting both Apple9 (M3/M4) and Apple10/11 (M5/M6).

Total diff: 7 runtime files + 4 test/golden files (`+530 / -254`); `runtime/engine` production line count is unchanged (`35611 / 35611`).

## M5 Pro Official ABBA Measurements (`1d0a4fd` vs `main` `9075511`, `--qsa indexer`)

Measured on Apple M5 Pro (20-core GPU, 48 GB) comparing latest `main` (`9075511`, `baseline-9075511.metallib`) vs Parts 1+2 combined (`splash.metallib`). Every case runs the full QSA pipeline (`project + pool + score + select + block_lists + sparse_attention + sparse_reduce`).

### `Qwen3.8-Flash-Next` (24Q/2KV, 12 QSA layers)

| Phase & Case (`--qsa indexer`) | Stock `9075511` (ms) | New (ms) | **Total Layer** | Indexer | Sparse Attn | Notes |
|---|---:|---:|---:|---:|---:|---|
| prefill `h=8192 R=2048` | 19.653 | 14.160 | **1.39x** | 1.33x | 1.40x | `list_entries` exact |
| prefill `h=32768 R=64` | 1.005 | 0.727 | **1.38x** | 1.46x | 1.30x | `list_entries` exact |
| prefill `h=32768 R=512` | 7.750 | 5.198 | **1.49x** | 1.74x | 1.41x | `list_entries` exact |
| prefill `h=32768 R=2048` | 26.983 | 18.228 | **1.48x** | 1.95x | 1.51x | *-105 ms/chunk across 12L* |
| prefill `h=131072 R=64` | 1.369 | 0.980 | **1.40x** | 1.75x | 1.33x | `list_entries` exact |
| prefill `h=131072 R=512` | 10.541 | 7.718 | **1.37x** | 1.94x | 1.39x | `list_entries` exact |
| prefill `h=131072 R=2048` | 37.707 | 26.287 | **1.43x** | 1.96x | 1.39x | *-137 ms/chunk across 12L* |
| prefill `h=258048 R=64` | 2.170 | 1.270 | **1.71x** | 2.09x | 1.55x | `list_entries` exact |
| prefill `h=258048 R=512` | 13.129 | 9.231 | **1.42x** | 1.84x | 1.43x | `list_entries` exact |
| prefill `h=258048 R=2048` | 50.844 | 33.921 | **1.50x** | 1.89x | 1.36x | *-203 ms/chunk across 12L* |
| verify `h=32768 L=1 R=8` | 0.189 | 0.176 | **1.08x** | 1.01x | 1.08x | `list_entries` exact |
| verify `h=131072 L=1 R=8` | 0.261 | 0.234 | **1.12x** | 1.06x | 1.13x | `list_entries` exact |
| verify `h=258048 L=1 R=8` | 0.344 | 0.311 | **1.11x** | 1.06x | 1.14x | `list_entries` exact |
| verify `h=258048 L=4 R=8` | 1.047 | 0.992 | **1.05x** | 1.25x | 1.05x | `list_entries` exact |

### `Qwen4-35B-A3B` (16Q/2KV, 10 QSA layers)

| Phase & Case (`--qsa indexer`) | Stock `9075511` (ms) | New (ms) | **Total Layer** | Indexer | Sparse Attn | Notes |
|---|---:|---:|---:|---:|---:|---|
| prefill `h=8192 R=2048` | 9.829 | 8.448 | **1.16x** | 1.45x | 1.14x | `list_entries` exact |
| prefill `h=32768 R=512` | 4.411 | 3.566 | **1.24x** | 1.51x | 1.08x | `list_entries` exact |
| prefill `h=32768 R=2048` | 13.500 | 10.535 | **1.28x** | 1.81x | 1.20x | *-30 ms/chunk across 10L* |
| prefill `h=131072 R=512` | 6.108 | 4.390 | **1.39x** | 1.86x | 1.12x | `list_entries` exact |
| prefill `h=131072 R=2048` | 22.448 | 15.658 | **1.43x** | 2.03x | 1.22x | *-68 ms/chunk across 10L* |
| prefill `h=258048 R=64` | 1.291 | 0.941 | **1.37x** | 1.83x | 1.14x | `list_entries` exact |
| prefill `h=258048 R=512` | 8.800 | 5.873 | **1.50x** | 1.87x | 1.18x | `list_entries` exact |
| prefill `h=258048 R=2048` | 32.465 | 21.906 | **1.48x** | 1.86x | 1.21x | *-106 ms/chunk across 10L* |
| verify `h=131072 L=4 R=16` | 0.915 | 0.798 | **1.15x** | — | — | `list_entries` exact |
| verify `h=258048 L=1 R=8` | 0.266 | 0.245 | **1.08x** | 1.09x | 1.05x | `list_entries` exact |
| verify `h=258048 L=4 R=8` | 0.753 | 0.675 | **1.12x** | 1.30x | 1.03x | `list_entries` exact |
| verify `h=258048 L=4 R=16` | 1.283 | 1.088 | **1.18x** | — | — | `list_entries` exact |

## Independent Community Cross-Checks

- **80-Core M3 Ultra (512 GB, Apple9, `@CarloArpini`)**: At `1d0a4fd3` vs `90755113`, **`0/195`** concurrent `qwen4-kernels` stress failures, **`5/5` bit-exact** 131K `Qwen4-35B-A3B` `decode-profile` digests matching `main` (`3.00` tok/cycle), Metal Shader Validation PASS across all suites, and **−1.4% to −4.4%** full-layer gains on Flash-Next (**−0.6% to −4.0%** on Qwen4 NVFP4 KV; indexer up to **−10%**).
- **16-Core M5 Pro (Apple10, `@pseudobacon`)**: `948/948` `q8_flash_attention` assertions pass (`cosine = 0.999995`), `1.471×` on Flash-Next 131K prefill, `1.430×` on Qwen4-35B-A3B 131K prefill, verify up to `1.152×`.
- **Production Splash 1.8.1 (`@kelvincht`)**: Deployed in production for `Qwen4-35B-A3B` on Splash 1.8.1; contributed the `#1193` `_halves` `paged-attention-plan` and `kernel-selection` warmup checks now integrated into `6531b0b`.

## Verification Completed (Splash 1.8.1, `553438b`)

- `make check-source`: **PASS** (`runtime/engine: 36384 production lines, budget 36384`)
- `MTL_SHADER_VALIDATION=1 ./build/engine-tests/qwen4-kernels build/splash.metallib` & `bitwise`: **PASS**
- `MTL_SHADER_VALIDATION=1 ./build/engine-tests/paged-attention-plan build/engine-tests/production-and-test.metallib` (CPU + full GPU, incl. INT8, BF16, NVFP4, `q8q_sparse[_located][_halves]` & `checkLocations` at `history = 8192`): **PASS**
- `./build/engine-tests/kernel-selection --library build/splash.metallib dev/tests/engine/kernel_selection_golden.txt`: **PASS** (`1,707` pipelines across `7,057,454` plans of 15 devices; `5,565/5,565` golden groups, only the 42 Apple10/11 sparse INT8 groups updated)
- `./build/engine-tests/execution-plans`, `./build/engine-tests/model-execution-plans`, `bash dev/tests/attention_sweep_cli.sh build/engine-tests/attention-sweep build/splash.metallib`, `MTL_SHADER_VALIDATION=1 attention-sweep --qsa indexer --shapes fn,q4`: **PASS**

## Questions Before Opening PR(s)

1. Would you prefer this as **two separate PRs** (Part 2 bit-exact Block Indexer first, Part 1 `q8q` sparse attention second — or vice versa) or a single combined PR?
2. For Part 1 (`q8q`), do you want real-model `docs/validate.md` perplexity checks on `Qwen4-35B-A3B` / `Qwen3.8-Flash-Next` attached before merge?

Both commits are clean, tested, and ready to open against `main` as soon as we align on scope.
