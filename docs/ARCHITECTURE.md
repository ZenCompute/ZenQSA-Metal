# ZenQSA-Metal Architecture, Hardware Findings & Full Benchmarks

This document covers the low-level Metal 4 MPP kernel design, Apple M5 microarchitectural findings (including negative roofline results), complete official ABBA benchmark tables, and verification details behind **ZenQSA-Metal**.

---

## 1. Bottleneck Analysis on Apple M5 Pro

Qwen4's sparse full-attention (QSA) layers (`Qwen4-35B-A3B`: 16Q/2KV `GQA=8`, `head_dim=256`; `Qwen3.8-Flash-Next`: 24Q/2KV `GQA=12`, `head_dim=256`) combine two stages:
1. **QSA Block Indexer ($O(N)$ with history)**: Scores every historical 4-token pooled block key across 4 ReLU heads (`D=128`), selects the top-512 blocks (+ causal tail), and compacts per-tile block union lists.
2. **Tile-Union Sparse Paged Attention ($O(1)$ per step)**: Attends only to the selected blocks in INT8 paged KV storage.

Profiling full QSA layers (`attention-sweep --qsa indexer`) from 8K to 256K on Apple M5 Pro (20-core GPU, 48 GB unified memory) shows a sharp regime transition:
- At **8K–64K**, sparse attention dominates (~75–90% of the layer).
- At **131K–256K**, the $O(N)$ Block Indexer grows to **38–62%** of the entire attention layer.

Accelerating only one half leaves up to half the layer untouched; ZenQSA-Metal optimizes both halves cleanly.

---

## 2. Part 1 — INT8-Query (`q8q`) Sparse Attention + Vectorized Softmax

Source: [`kernels/qsa_sparse_attention.metal`](../kernels/qsa_sparse_attention.metal) | Splash Patch: [`patches/splash/0001-qsa-q8q-sparse-attention.patch`](../patches/splash/0001-qsa-q8q-sparse-attention.patch)

### Key Design Points
1. **Zero-Allocation On-the-Fly INT8 Query Quantization (`q8q`)**:
   - Each fused row is quantized symmetrically across its 4 softmax lanes (64 dims/lane for `D=256`, reduced via `simd_shuffle_xor(..., 1)` and `simd_shuffle_xor(..., 2)`).
   - INT8 query codes (`M × D` bytes) are written directly into the split's `partials` buffer (`4 × M × D` FP32 bytes), which is only written at the end of the step loop (`running.store`) — **+0 B extra workspace**.
   - Each thread keeps its pass's per-row `score_scale` in registers (`score_scale0` / `score_scale1`), adding **+0 B threadgroup memory** (`21,584 B` for `GQA-8`, `28,112 B` for `GQA-12`, matching `q8` identically).
   - **4-Barrier Overlapped Metadata Loading + Single Pre-Loop `mem_device` Fence**: Pre-loads step 0 block/page metadata before the loop, folds the one-time `mem_device` visibility fence for INT8 query writes into that single initial barrier (zero per-step branch inside the hot loop), and overlaps each subsequent step's metadata load alongside `pv.run` (cutting per-step barriers from 5 to 4 and eliminating the trailing barrier on the final step).
   - Executes native Apple10+ `int8_t × int8_t -> int` MPP `matmul2d` (**1.81×** raw QK throughput over `bfloat × int8_t -> float`: `3.58 ms` vs `6.48 ms` for `M=96, N=32, D=256`).
2. **Bit-Exact Vectorized Softmax (`q8_vec`)**:
   - Replaces scalar loads/stores in `qsa_sparse_softmax_lane` with `vec<Score, 4>` / `float4` / `bfloat4`.
   - **100% bit-for-bit identical** to scalar softmax on `q8`, delivering **1.04×–1.13×** on Apple9 (M3/M4) as well as Apple10+ (M5/M6).
3. **Register-Aware `M=96` Scheduling & 2D Grid Order**:
   - Uses an unbranched single-pass softmax on `M=64` (`GQA-8`) and a deliberately **non-unrolled** 2-pass loop on `M=96` (`GQA-12`).
   - Dispatches on Splash's flattened 2D grid `(splits * KV_HEADS, num_tiles, 1)` (`kv_head = group.x % 2`, `split = group.x / 2`, `tile = group.y`).

### Standalone vs Full Splash `q8q` Speedup Explained
Raw MPP `QK` (`M=96, N=32, D=256`) is **1.81×** faster in `int8 × int8 -> int` than `bfloat × int8 -> float`. In the minimal standalone kernel (flat KV buffers, no 8-lane page table, KV extent decoding, or speculative-tree masks), `PV` (`bfloat × int8 -> float`) + gather takes ~70% of runtime, yielding ~**1.08×–1.16×** end-to-end on the attention kernel alone. In production Splash (which carries 8 lane page tables, extent addressing, and verify-tree masks), `BF16-Q` (`attention_q8_sparse_kv2_g12_vt`) hits an M5 register-pressure cliff (`30.8 ms` at `h=131K R=2048`), whereas `INT8-Q` (`q8q`) drops straight down to standalone `q8q` throughput (`20.3 ms`, **1.52×**).

---

## 3. Part 2 — 64-Row Shared-Key Block Indexer & 2-Pass 12-Bit Ballot Select

Source: [`kernels/qsa_block_indexer.metal`](../kernels/qsa_block_indexer.metal) | Splash Patch: [`patches/splash/0002-qsa-block-indexer-tiling-and-2pass-select.patch`](../patches/splash/0002-qsa-block-indexer-tiling-and-2pass-select.patch)

### Key Design Points (100% Bit-Exact)
1. **64-Row Shared-Key Tiled Prefill (`qsa_indexer_score_tiled64`)**:
   - Replaces the naive `8 rows × 32 blocks` staged-Q kernel with two 32-row (`M=128, N=32, D=128`) MPP `matmul2d` passes sharing each staged 32-block key tile (**8× less pooled-key DRAM bandwidth**, `24,576 B` TGEM).
   - Reads contiguous `device bfloat *` queries directly in `matmul2d` (eliminating query staging and keeping TGEM small for high occupancy).
   - Loops over up to 8 consecutive 32-block steps per threadgroup, resolves one uniform page-table entry per simdgroup (each 8-block KV page = `128 uint4` chunks = 4 full simdgroups, zero extra barrier), and reduces the 4 indexer heads in `float4` chunks.
   - Compiles `verify8` and `verify16` as separate lean pipelines with **union-aliased** `QsaStagedScoreTile` (`tile.products` aliases `tile.k` after `matmul.run` finishes reading `k`): `verify8` / `score_small` stays at **`16,384 B` (16 KiB, 2 TGs/core)** and `verify16` shrinks from `32 KiB` down to **`24,576 B` (24 KiB)**.
   - Targets **`kMinScoreGroups = 256`** per score dispatch so large GPUs (up to 80-core Apple M3 Ultra) remain fully saturated at 32K history while retaining multi-step block loops (`steps <= 8`) at 128K–256K.
2. **Cache-Bounded Batching + 2-Pass 12-Bit Fused-Ballot Select (`qsa_indexer_select_2pass`)**:
   - Caps each `score → select` batch working set to **32 MiB** (`8M` floats) so `scores` stay SLC-resident instead of spilling at 256K (`64 MiB`).
   - **Pass 1 (DRAM)**: 12-bit (`4096`-bin, `16 KiB`) histogram over non-negative ReLU FP32 scores (IEEE-754 uint order == float order).
   - **Pass 2 (DRAM, fused)**: Emits all strictly-above bitmap words (and the causal tail bit) via `simd_ballot` while simultaneously gathering `bin0`'s `(score, block)` pairs into TGEM (`<= 1920` candidates, `31,808 B < 32 KiB`; `bin0_count` is published via `threshold[3]` before the Pass-1 barrier so the overflow `else` branch never races against `histogram` zeroing).
   - **Zero-Loop 1-Bin/Thread TGEM Refinement**: Runs `1-bin/thread` sub-passes over `x.candidates` (`8`-bit = `256` bins on 256 threads in standalone; `10`-bit = `1024` bins on 1024 threads / `8`-bit on 256 threads in Splash) with single predicated clear (`if (tid < bins)`) and loop-free `qsa_fast_threshold`, then ORs winning `bin0` bits directly into the bitmap via `atomic_fetch_or`.
   - **Exact Tie-Break / Overflow Fallback**: If `bin0_count > 1920` or an exact score tie lands at rank `512`, falls back to a deterministic bitmap pass breaking ties toward earlier block indices — **100% bit-for-bit identical** to FP64 CPU reference and naive multi-pass radix select.

> **Why not fuse `score` and `select` into one single kernel?**
> At 131K–256K context, a single row produces 32K–64K block scores (`128–256 KiB`), far exceeding Apple GPU's `32 KiB` threadgroup memory. Maintaining a per-row streaming top-512 heap in TGEM would force 1-row threadgroups and forfeit the **8× key-bandwidth reuse** of 64-row tiling. Keeping `tiled64 score` + `32 MiB SLC-bounded batching` + `2-pass ballot select` is Pareto-optimal on M5.

---

## 4. Apple M5 / Metal 4 Hardware Findings (Including Negative Results)

1. **`M=96` 2-Pass Softmax Unroll Cliff**: Adding `#pragma unroll` to the 2-pass softmax loop on `GQA-12` (`M=96`) doubles per-thread register pressure and regresses M5 Pro prefill by **~12%** (`1.48× → 1.32×`). Keeping the loop non-unrolled with register-held `score_scale` avoids spilling completely.
2. **Direct Device `Q` Beats TGEM Staging for MPP `matmul2d`**: Feeding contiguous `device bfloat *` queries directly to `matmul2d` (staging only `tile.k` in TGEM) beats copying `q` into TGEM by **1.5×–2.0×** on `verify R=16` while capping `tiled64` TGEM at `24 KiB`.
3. **2D Sparse Grid Order, 80-Core Saturation & Zero-Loop Sub-Passes**: Flattening sparse attention dispatch to `(splits * KV_HEADS, num_tiles, 1)` avoids Apple M5 3D-grid scheduling overhead; raising the minimum score grid floor to `kMinScoreGroups = 256` keeps 80-core Ultra GPUs saturated at 32K; switching in-TGEM candidate radix refinement to 1-bin/thread zero-loop `qsa_fast_threshold` removes 4096-bin clear/scan overhead and lifts short-context (`8K`) standalone indexing to **`1.25×`**.
4. **Honest Negative Roofline Findings (Measured & Discarded)**:
   - **`MXFP4` / `NVFP4` on M5 INT8 Prefill GEMM/MoE**: Empirically slower than Splash's 128-row BF16 staged GEMM (`14.09 ms` / `21.69 ms` vs `13.24 ms`). Unlike NVIDIA SM120 Blackwell (which has hardware `mma.sync.m16n8k64.kind::mxf4nvf4` Tensor Cores used by [ZenQSA](https://github.com/ZenCompute/ZenQSA)), Apple M5 has no hardware block-scaled FP4 MMA instruction, so per-thread codebook lookup + 16/32-element scale folding cannot amortize over 32-row INT8 tiles.
   - **`HyperConnection` `float4`/`bfloat4` Vectorization**: `combine_norm` and `mix` are already DRAM-bandwidth saturated on M5 Pro (`0.3%–7%` at 2048 rows and minor decode regression at `R=8/16`), so the experiment was cleanly discarded.

---

## 5. Complete Official Splash ABBA Benchmarks

### 5.1 Apple M5 Pro (`main` at `9075511` vs PR `#1088` `1d0a4fd`)

Measured inside [incoai/splash](https://github.com/incoai/splash) (`main` at `9075511` — already including `#1041` 4-barrier sparse attention, `#992` 16 KiB aliased score tiles, `#1044` sharded decode select, and `#1098` NVFP4 KV) running the full QSA layer (`project + pool + score + select + block_lists + sparse_attention + sparse_reduce`) in interleaved ABBA order:

#### `Qwen3.8-Flash-Next` (24Q / 2KV, `GQA=12`, 12 QSA layers)

| Phase & Shape (`--qsa indexer`) | Stock `9075511` (ms) | **ZenQSA-Metal (ms)** | **Total Layer** | Indexer | Sparse Attn | Notes |
|---|---:|---:|---:|---:|---:|---|
| prefill `h=8K, R=2048` | 19.653 | **14.160** | **1.39×** | 1.33× | 1.40× | `list_entries` exact |
| prefill `h=32K, R=64` | 1.005 | **0.727** | **1.38×** | 1.46× | 1.30× | `list_entries` exact |
| prefill `h=32K, R=512` | 7.750 | **5.198** | **1.49×** | 1.74× | 1.41× | `list_entries` exact |
| prefill `h=32K, R=2048` | 26.983 | **18.228** | **1.48×** | **1.95×** | **1.51×** | *−105 ms/chunk across 12L* |
| prefill `h=131K, R=64` | 1.369 | **0.980** | **1.40×** | 1.75× | 1.33× | `list_entries` exact |
| prefill `h=131K, R=512` | 10.541 | **7.718** | **1.37×** | 1.94× | 1.39× | `list_entries` exact |
| prefill `h=131K, R=2048` | 37.707 | **26.287** | **1.43×** | **1.96×** | **1.39×** | *−137 ms/chunk across 12L* |
| prefill `h=258K, R=64` | 2.170 | **1.270** | **1.71×** | **2.09×** | 1.55× | `list_entries` exact |
| prefill `h=258K, R=512` | 13.129 | **9.231** | **1.42×** | 1.84× | 1.43× | `list_entries` exact |
| prefill `h=258K, R=2048` | 50.844 | **33.921** | **1.50×** | **1.89×** | **1.36×** | *−203 ms/chunk across 12L* |
| verify `h=32K, L=1, R=8` | 0.189 | **0.176** | **1.08×** | 1.01× | 1.08× | `list_entries` exact |
| verify `h=32K, L=4, R=8` | 0.611 | **0.586** | **1.04×** | 1.05× | 1.04× | `list_entries` exact |
| verify `h=131K, L=1, R=8` | 0.261 | **0.234** | **1.12×** | 1.06× | 1.13× | `list_entries` exact |
| verify `h=131K, L=4, R=8` | 0.865 | **0.813** | **1.06×** | 1.03× | 1.03× | `list_entries` exact |
| verify `h=258K, L=1, R=8` | 0.344 | **0.311** | **1.11×** | 1.06× | 1.14× | `list_entries` exact |
| verify `h=258K, L=4, R=8` | 1.047 | **0.992** | **1.05×** | **1.25×** | 1.05× | `list_entries` exact |

#### `Qwen4-35B-A3B` (16Q / 2KV, `GQA=8`, 10 QSA layers)

| Phase & Shape (`--qsa indexer`) | Stock `9075511` (ms) | **ZenQSA-Metal (ms)** | **Total Layer** | Indexer | Sparse Attn | Notes |
|---|---:|---:|---:|---:|---:|---|
| prefill `h=8K, R=2048` | 9.829 | **8.448** | **1.16×** | 1.45× | 1.14× | `list_entries` exact |
| prefill `h=32K, R=512` | 4.411 | **3.566** | **1.24×** | 1.51× | 1.08× | `list_entries` exact |
| prefill `h=32K, R=2048` | 13.500 | **10.535** | **1.28×** | 1.81× | 1.20× | *−30 ms/chunk across 10L* |
| prefill `h=131K, R=512` | 6.108 | **4.390** | **1.39×** | 1.86× | 1.12× | `list_entries` exact |
| prefill `h=131K, R=2048` | 22.448 | **15.658** | **1.43×** | **2.03×** | 1.22× | *−68 ms/chunk across 10L* |
| prefill `h=258K, R=64` | 1.291 | **0.941** | **1.37×** | 1.83× | 1.14× | `list_entries` exact |
| prefill `h=258K, R=512` | 8.800 | **5.873** | **1.50×** | 1.87× | 1.18× | `list_entries` exact |
| prefill `h=258K, R=2048` | 32.465 | **21.906** | **1.48×** | **1.86×** | 1.21× | *−106 ms/chunk across 10L* |
| verify `h=131K, L=4, R=16` | 0.915 | **0.798** | **1.15×** | — | — | `list_entries` exact |
| verify `h=258K, L=1, R=8` | 0.266 | **0.245** | **1.08×** | 1.09× | 1.05× | `list_entries` exact |
| verify `h=258K, L=4, R=8` | 0.753 | **0.675** | **1.12×** | **1.30×** | 1.03× | `list_entries` exact |
| verify `h=258K, L=4, R=16` | 1.283 | **1.088** | **1.18×** | — | — | `list_entries` exact |

*(Earlier M5 Pro ABBA against pre-`#1041`/`#992` `main` at `fff7d4e` measured **1.43×–1.66×** on Flash-Next and **1.22×–1.51×** on Qwen4-35B-A3B; after rebasing onto `9075511`, both baseline and ZenQSA-Metal improved in absolute latency while ZenQSA-Metal retains a **1.43×–1.50×** long-context advantage. In-process 3-way attribution for Part 1 alone also confirmed zero regressions across all 36 `overlapping` cases.)*

### 5.2 Independent Apple9 Cross-Validation (80-Core Apple M3 Ultra, 512 GB)

Independently benchmarked on [incoai/splash#1088](https://github.com/incoai/splash/pull/1088#issuecomment-7548770358) by Splash contributor `@CarloArpini` (macOS 26.5.1, `b70b8a19` vs `fff7d4e0`, `--shapes fn --qsa indexer`, ABBA, Metal Shader Validation enabled). Because `q8q` is Apple10/11-only, Apple9 isolates vectorized softmax + the bit-exact tiled/2-pass Block Indexer:

| Case (`Qwen3.8-Flash-Next`) | History | Fused Layer (`base → PR`) | Attention Part | Indexer Part |
|---|---:|---|---|---|
| prefill `R=512` | 32K | `5.108 → 4.997 ms` (**−2.2%**) | `4.739 → 4.604 ms` | `0.388 → 0.400 ms` *(+3%)* |
| prefill `R=2048` | 32K | `17.416 → 16.839 ms` (**−3.3%**) | `15.870 → 15.307 ms` | `1.547 → 1.569 ms` *(+1%)* |
| prefill `R=512` | 128K | `6.865 → 6.609 ms` (**−3.7%**) | `5.643 → 5.496 ms` | `1.191 → 1.103 ms` (**−7%**) |
| prefill `R=2048` | 128K | `23.709 → 22.704 ms` (**−4.2%**) | `19.122 → 18.552 ms` | `4.724 → 4.234 ms` (**−10%**) |
| prefill `R=512` | 252K | `8.518 → 8.093 ms` (**−5.0%**) | `6.165 → 6.015 ms` | `2.354 → 2.093 ms` (**−11%**) |
| prefill `R=2048` | 252K | `30.495 → 28.571 ms` (**−6.3%**) | `20.953 → 20.190 ms` | `9.389 → 8.297 ms` (**−12%**) |
| verify `L=1/4, R=8/16` | 32K / 128K / 252K | **−1.4% to −4.3%** (all 12 cases faster) | — | 128K–252K up to **−8%** *(32K +2%–+9%)* |

- On `--qsa overlapping` (`R=2048`, sparse attention alone), vectorized softmax cut latency from **`18.08 → 17.51 ms` (−3.1%)** at both 32K and 128K, with **0 output digest diffs**.
- The small 32K indexer overhead (`+1% to +9%`, a few µs on 80 cores) led directly to the `1d0a4fd` / standalone upgrades (`kMinScoreGroups = 256`, union-aliased `16 KiB` / `24 KiB` score tiles, zero-loop 1-bin/thread `fast_threshold` TGEM refinement, and `threshold[3]` bin-count publication eliminating the overflow-path `histogram` WAR race spotted on 80-core M3 Ultra).

---

## 6. Complete Standalone Benchmark Suite (`make bench`, Apple M5 Pro)

### QSA Block Indexer (8K–256K, 100% Bit-Exact)

| Shape (`history, rows`) | Naive (ms) | **Optimized (ms)** | **Speedup** | Score | Select | Bitmap Digest |
|---|---:|---:|---:|---:|---:|---|
| prefill `h=8K, R=64` | 0.056 | **0.044** | **1.25×** | 1.64× | 0.69× | **EXACT** |
| prefill `h=32K, R=64` | 0.076 | **0.051** | **1.50×** | 1.96× | 0.76× | **EXACT** |
| prefill `h=32K, R=512` | 0.581 | **0.339** | **1.71×** | 2.30× | 1.16× | **EXACT** |
| prefill `h=131K, R=512` | 2.620 | **1.504** | **1.74×** | 2.09× | 1.31× | **EXACT** |
| prefill `h=131K, R=2048` | 10.748 | **6.000** | **1.79×** | 2.23× | 1.12× | **EXACT** |
| prefill `h=256K, R=512` | 5.390 | **3.627** | **1.49×** | 2.40× | 1.15× | **EXACT** |
| prefill `h=256K, R=2048` | 23.425 | **15.046** | **1.56×** | 2.42× | 1.16× | **EXACT** |
| verify `h=131K, R=8` | 0.081 | **0.069** | **1.16×** | 1.05× | 1.16× | **EXACT** |
| verify `h=131K, R=16` | 0.122 | **0.084** | **1.46×** | 1.46× | 1.16× | **EXACT** |
| verify `h=256K, R=16` | 0.280 | **0.203** | **1.38×** | 1.42× | 1.22× | **EXACT** |

### Full Standalone QSA Layer (`Indexer + BlockList + Sparse Attention + Reduce`)

| Model & Shape | Baseline (ms) | **ZenQSA-M4 (ms)** | **Speedup** | Indexer Share (`base → opt`) |
|---|---:|---:|---:|---|
| `Qwen4-35B (G8)` `h=32K, R=64` | 0.557 | **0.516** | **1.08×** | 13.9% → 9.9% |
| `Qwen4-35B (G8)` `h=131K, R=512` | 6.821 | **5.066** | **1.35×** | 39.3% → 30.6% |
| `Qwen4-35B (G8)` `h=131K, R=2048` | 27.172 | **18.634** | **1.46×** | 39.5% → 32.2% |
| `Qwen4-35B (G8)` `h=256K, R=2048` | 37.031 | **28.463** | **1.30×** | 59.6% → 51.4% |
| `FlashNext (G12)` `h=32K, R=64` | 1.014 | **0.928** | **1.09×** | 7.5% → 5.5% |
| `FlashNext (G12)` `h=131K, R=512` | 9.433 | **7.247** | **1.30×** | 29.8% → 20.7% |
| `FlashNext (G12)` `h=131K, R=2048` | 38.463 | **27.956** | **1.38×** | 29.0% → 22.0% |
| `FlashNext (G12)` `h=256K, R=2048` | 49.857 | **38.782** | **1.29×** | 46.8% → 38.1% |
| `FlashNext (G12)` `h=131K, R=16` (verify) | 0.507 | **0.464** | **1.09×** | 21.3% → 17.2% |

---

## 7. Full Verification Matrix

- **Standalone (`MTL_SHADER_VALIDATION=1 ./build/test_qsa_metal`, 19/19 PASS, `-Wall -Wextra -Werror`)**:
  - TGEM verified: `GQA-8 q8/q8q = 21,584 B`, `GQA-12 q8/q8q = 28,112 B`, `tiled64 = 24,576 B`, `verify8 = 16,384 B`, `verify16 = 24,576 B`, `select2pass = 31,808 B`.
  - `q8_vec` vs `q8_scalar`: **0 bit mismatches** across all `GQA-8` and `GQA-12` dense/sparse/growing-maxima/edge cases.
  - `q8q` vs FP64 CPU oracle: **`cosine = 0.999996–0.999997`** (`rel_l2 = 0.0026–0.0029`), exact `0` / `NaN` / `+Inf` propagation.
  - Block Indexer & Block-List Builder: **0 bitmap diffs**, **0 block-list diffs**, FP64 score max error `<= 2.2e-7`, plus all 4 adversarial select stress tests (`exact_tie_rank512`, `bin0_overflow_3200`, `all_zeros_global_tie`, `pass1_exact_all`).
- **Upstream Splash Verification (`main` `9075511` / PR `#1088` `1d0a4fd`)**:
  - `make check-source`: **PASS** (`runtime/engine: 35611 / 35611` production line budget).
  - `MTL_SHADER_VALIDATION=1 ./build/engine-tests/qwen4-kernels` & `qwen4-kernels ... bitwise` (including sharded decode rank tests), `q8-flash-attention`, `paged-attention-plan` (INT8, BF16, NVFP4, 8K located), `execution-plans`, `model-execution-plans`, `dev/tests/attention_sweep_cli.sh`: **ALL PASS**.
  - `./build/engine-tests/kernel-selection --library build/splash.metallib dev/tests/engine/kernel_selection_golden.txt`: **PASS** across all **1,482 pipelines** and **6,219,526 plans** of 15 Apple Silicon devices (**5,550/5,550** golden groups; only the 42 Apple10/11 sparse INT8 groups updated).
  - Independent Apple9 (80-core M3 Ultra) Shader Validation + ABBA verification (`@CarloArpini`): **ALL PASS**, **0 output digest diffs**.
