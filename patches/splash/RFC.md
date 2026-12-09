# RFC: End-to-End Qwen4 QSA Acceleration (`q8q` Sparse Attention + Tiled Block Indexer & 2-Pass Select)

## Context

- **Splash version:** `main` at `fff7d4e` (post `1.7.6`)
- **Hardware / OS:** Apple M5 Pro (20-core GPU, 48 GB unified memory), macOS 27.2 (26B118), Metal 4
- **Target models:** Qwen4 QSA models — `Qwen4-35B-A3B` (`_kv2_g8_vt`, 16Q/2KV, 10 QSA layers) and `Qwen3.8-Flash-Next` (`_kv2_g12_vt`, 24Q/2KV, 12 QSA layers)

Profiling full QSA layers (`attention-sweep --shapes fn --qsa indexer`) from 8K to 256K on Apple M5 Pro shows two complementary bottlenecks across the QSA pipeline:

1. **Sparse attention (dominant at 8K–131K, $O(1)$ per step):** Dense paged attention (`attention_q8q_split*`) and relative attention (`relative_attention_q8q_*`) already score INT8 KV pages against INT8 queries on Apple10/11, while sparse QSA attention is still gated off by `!sparse` in `PagedAttention::plan`. In addition, `splash_sparse_softmax_lane` uses scalar loads/stores rather than `vec<Score, 4>` / `float4` / `bfloat4`.
2. **QSA Block Indexer (grows $O(N)$ with history, reaching 38–62% of the entire attention layer at 131K–256K):**
   - `block_indexer_score` currently launches one `8 rows × 32 blocks` threadgroup per tile with no block loop (~516K threadgroups at 256K / `R=2048`), reloading queries ~2,000×, keys 256×, and performing 512 page-table lookups per 4 KV pages.
   - `block_indexer_select` reads the full FP32 `scores` buffer 2–4 times from DRAM (and at 256K, `kPrefillScoreRows = 256` makes `scores` 64 MiB, evicting from SLC between `score` and `select`).

## Proposal (Two Clean, Independent Commits)

The prototype is split into two self-contained commits that can be reviewed/merged either together or as stacked PRs:

### Part 1 — INT8-Query (`q8q`) Sparse Attention + Vectorized Softmax
- **`runtime/metal/kernels/common/sparse_attention_tile.h`**:
  - Vectorize `splash_sparse_softmax_lane` to `vec<Score, 4>` / `float4` / `bfloat4` (bit-for-bit identical output on existing `q8` kernels; also speeds up Apple9 M3/M4 by 4–12%).
  - Add `bool Int8Queries = false` to `splash_sparse_attention_tile`: quantize queries into the split's `partials` slot via `splash_attention_query_codes`, keep per-pass `score_scale` in registers (**+0 B** threadgroup memory: `28144 B` for `_kv2_g12_vt`, `21616 B` for `_kv2_g8_vt`), fold the one-time `mem_device` fence into step 0's existing pre-QK barrier, and run `int8_t × int8_t -> int` `matmul2d`.
- **`runtime/metal/kernels/shared/sparse_attention.metal`**: Compile `attention_q8q_sparse[_located]_kv2_g{12,8}_vt`.
- **`runtime/ops/PagedAttention.cpp`**: Remove the `!sparse` special case so sparse attention shares `calibration.int8QueriesFromPages` (8 pages/split on Apple10/11, `kNever` on Apple9), wiring `locatedSplitPipeline_` identically.

### Part 2 — Tiled 64-Row QSA Block Indexer + 2-Pass 12-Bit Ballot Select (**100% Bit-Exact**)
- **`runtime/metal/kernels/shared/block_indexer.metal`**, **`runtime/ops/BlockIndexer.cpp`**, **`runtime/metal/abi/BlockIndexer.h`**:
  - **64-row key reuse + block loop (`block_indexer_score`)**: Each threadgroup reads `q` directly from device memory across two 32-row (`M = 128`) `matmul2d` passes sharing each staged 32-block key tile (**8× less key DRAM bandwidth**, 24 KiB TGEM), looping over up to 8 consecutive 32-block steps per threadgroup with uniform per-simdgroup page lookup (zero extra barrier) and `float4` ReLU-sum score stores. Odd non-64-multiple tail batches run a dedicated lean 8-row `block_indexer_score_small`.
  - **Separate lean verify kernels (`block_indexer_score_tree` / `block_indexer_score_tree16`)**: Avoid compiling two `matmul2d` geometries into one verify kernel; full 8-row and 16-row lanes read `q` directly from device memory across multi-step block loops.
  - **Cache-bounded batching + 2-pass 12-bit fused-ballot `block_indexer_select`**: Keep each `score -> select` batch within 32 MiB (`8M` floats) and upgrade `indexer_select_row` to a 12-bit (4096-bin) Pass 1 + fused Pass 2 that emits strictly-above bitmap words via `simd_ballot` while gathering `bin0`'s `(score, block)` pairs into TGEM (`<= 1920` candidates), finishing remaining radix passes and bit marks in TGEM without Pass 3/4 DRAM reads (exact fallback preserved for ties and overflow).
  - **100% bit-for-bit identical** output digests across all 28 tested prefill & verify shapes (8K–256K), benefiting both Apple9 (M3/M4) and Apple10/11 (M5/M6).

Total diff: 6 runtime files + 4 test/golden files (`+523 / -251`); `runtime/engine` production line count is unchanged (`35321 / 35321`).

## M5 Pro Official ABBA Measurements (`--qsa indexer`, End-to-End QSA Layer)

Measured on Apple M5 Pro (20-core GPU, 48 GB) via `dev/benchmarks/abba.py` (R1/R2/R3/R4) comparing stock `main` (`fff7d4e`, `baseline.metallib`) vs Parts 1+2 combined (`splash.metallib`). Every case runs the full QSA pipeline (`project + pool + score + select + block_lists + sparse_attention + sparse_reduce`).

### `Qwen3.8-Flash-Next` (24Q/2KV, 12 QSA layers)

| Phase & Case (`--qsa indexer`) | Stock (ms) | New (ms) | **Total Layer** | Indexer | Score | Select | Sparse Attn | ABBA Noise / Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| prefill `h=8192 R=64` | 0.765 | 0.573 | **1.335x** | 1.11x | 1.38x | 1.00x | 1.38x | 0.55% **pass** |
| prefill `h=32768 R=64` | 1.016 | 0.743 | **1.367x** | 1.44x | 1.83x | 1.14x | 1.40x | 1.17% **pass** |
| prefill `h=32768 R=2048` | 28.575 | 19.745 | **1.447x** | 1.76x | 2.40x | 1.01x | 1.44x | 15.02% |
| prefill `h=131072 R=512` | 10.780 | 6.937 | **1.554x** | 2.04x | 2.51x | 1.25x | 1.45x | 6.96% |
| prefill `h=131072 R=2048` | 42.274 | 25.434 | **1.662x** | 2.13x | 2.64x | 1.27x | 1.52x | 11.73% (*-202 ms/chunk across 12L*) |
| prefill `h=258048 R=512` | 14.145 | 8.725 | **1.621x** | 2.02x | 2.66x | 1.06x | 1.44x | 7.88% |
| prefill `h=258048 R=2048` | 55.386 | 34.594 | **1.601x** | 2.06x | 2.73x | 1.08x | 1.48x | 15.22% (*-250 ms/chunk across 12L*) |
| verify `h=32768 L=1 R=16` | 0.309 | 0.253 | **1.223x** | 1.03x | 1.00x | 1.06x | 1.28x | 0.31% **pass** |
| verify `h=131072 L=1 R=16` | 0.439 | 0.351 | **1.250x** | 1.14x | 1.16x | 1.16x | 1.27x | 0.18% **pass** |
| verify `h=131072 L=4 R=8` | 0.914 | 0.806 | **1.134x** | 1.03x | 1.01x | 1.13x | 1.08x | 0.85% **pass** |
| verify `h=131072 L=4 R=16` | 1.506 | 1.218 | **1.236x** | 1.32x | 1.39x | 1.22x | 1.23x | 1.05% **pass** |
| verify `h=258048 L=1 R=16` | 0.543 | 0.445 | **1.219x** | 1.23x | 1.27x | 1.23x | 1.19x | 0.28% **pass** |

### `Qwen4-35B-A3B` (16Q/2KV, 10 QSA layers)

| Phase & Case (`--qsa indexer`) | Stock (ms) | New (ms) | **Total Layer** | Indexer | Score | Select | Sparse Attn | ABBA Noise / Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| prefill `h=32768 R=64` | 0.610 | 0.521 | **1.171x** | 1.44x | 1.84x | 1.13x | 1.13x | 0.08% **pass** |
| prefill `h=32768 R=512` | 3.812 | 3.120 | **1.222x** | 1.75x | 2.30x | 1.11x | 1.18x | 1.11% **pass** |
| prefill `h=131072 R=512` | 6.365 | 4.546 | **1.400x** | 2.04x | 2.51x | 1.25x | 1.16x | 4.49% **pass** |
| prefill `h=131072 R=2048` | 23.990 | 16.452 | **1.458x** | 2.16x | 2.66x | 1.30x | 1.19x | 6.25% (*-75 ms/chunk across 10L*) |
| prefill `h=258048 R=64` | 1.341 | 0.967 | **1.387x** | 1.90x | 2.30x | 1.32x | 1.14x | 0.78% **pass** |
| prefill `h=258048 R=512` | 8.952 | 6.034 | **1.484x** | 1.95x | 2.54x | 1.07x | 1.17x | 2.53% **pass** |
| prefill `h=258048 R=2048` | 34.178 | 22.638 | **1.510x** | 2.02x | 2.66x | 1.07x | 1.27x | 5.98% (*-115 ms/chunk across 10L*) |
| verify `h=32768 L=1 R=8` | 0.127 | 0.116 | **1.096x** | 1.03x | 1.06x | 1.03x | 1.04x | 1.54% **pass** |
| verify `h=32768 L=4 R=16` | 0.620 | 0.574 | **1.080x** | 1.15x | 1.14x | 1.23x | 1.07x | 2.28% **pass** |
| verify `h=258048 L=1 R=8` | 0.267 | 0.247 | **1.082x** | 1.05x | 0.98x | 1.28x | 1.07x | 1.73% **pass** |
| verify `h=258048 L=4 R=8` | 0.767 | 0.693 | **1.105x** | 1.28x | 1.32x | 1.24x | 0.99x | 2.22% **pass** |
| verify `h=258048 L=4 R=16` | 1.307 | 1.033 | **1.266x** | 1.49x | 1.60x | 1.28x | 1.06x | 1.27% **pass** |

*(In-process 3-way interleaved attribution for Part 1 alone also confirmed zero regressions across all 36 `overlapping` cases: softmax vectorization alone is bit-for-bit identical and gives 1.04x–1.13x, with `q8q` adding 1.22x–1.35x on Flash-Next prefill and 1.07x–1.15x on Qwen4-35B prefill.)*

## Verification Completed

- `make architecture-check`: **PASS** (`runtime/engine: 35321 production lines, budget 35321`)
- `qwen4-kernels` (FP64 CPU oracle for all QSA indexer prefill/verify/ragged-tree/tie-break/1M-YaRN tests): **PASS** (28/28 `attention-sweep --qsa indexer` digests bit-for-bit identical before/after Part 2)
- `q8-flash-attention` (extended with `int8Queries = true` for `_kv2_g12_vt` and `_kv2_g8_vt`): **PASS** (`q8_cosine = 0.99980–0.999998`, QSA masks, ragged trees, 32K history, growing maxima, NaN/Inf)
- `paged-attention-plan` (extended with sparse `q8q` thresholds + `checkLocations` at `history = 8192`): **PASS** (including bit-for-bit `q8q_sparse_located == q8q_sparse`)
- `kernel-selection --library build/splash.metallib dev/tests/engine/kernel_selection_golden.txt`: **PASS** (all 1,422 pipelines across 6,219,496 plans of 15 devices verified; only the 42 Apple10/11 sparse attention groups updated)
- `execution-plans`, `model-execution-plans`, `attention_sweep_cli.sh`: **PASS**

## Questions Before Opening PR(s)

1. Would you prefer this as **two separate PRs** (Part 2 bit-exact Block Indexer first, Part 1 `q8q` sparse attention second — or vice versa) or a single combined PR?
2. For Part 1 (`q8q`), do you want real-model `docs/validate.md` perplexity checks on `Qwen4-35B-A3B` / `Qwen3.8-Flash-Next` attached before merge?

Both commits are clean, tested, and ready to open against `main` as soon as we align on scope.
