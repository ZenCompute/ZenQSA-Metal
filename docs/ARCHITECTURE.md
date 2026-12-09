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
   - The one-time `mem_device` visibility fence for INT8 query writes is folded into step 0's existing pre-QK `threadgroup_barrier`, so later steps pay zero device-fence cost.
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
   - Compiles `verify8` and `verify16` as separate lean pipelines so no single verify kernel pays register bloat for two `matmul2d` geometries.
2. **Cache-Bounded Batching + 2-Pass 12-Bit Fused-Ballot Select (`qsa_indexer_select_2pass`)**:
   - Caps each `score → select` batch working set to **32 MiB** (`8M` floats) so `scores` stay SLC-resident instead of spilling at 256K (`64 MiB`).
   - **Pass 1 (DRAM)**: 12-bit (`4096`-bin, `16 KiB`) histogram over non-negative ReLU FP32 scores (IEEE-754 uint order == float order).
   - **Pass 2 (DRAM, fused)**: Emits all strictly-above bitmap words (and the causal tail bit) via `simd_ballot` while simultaneously gathering `bin0`'s `(score, block)` pairs into TGEM (`<= 1920` candidates, `31,792 B < 32 KiB`).
   - **TGEM Refinement**: Runs 8-bit (`256`-bin) sub-passes over `x.candidates` (`16×` fewer histogram clears than 12-bit), then ORs winning `bin0` bits directly into the bitmap via `atomic_fetch_or`.
   - **Exact Tie-Break / Overflow Fallback**: If `bin0_count > 1920` or an exact score tie lands at rank `512`, falls back to a deterministic bitmap pass breaking ties toward earlier block indices — **100% bit-for-bit identical** to FP64 CPU reference and naive multi-pass radix select.

> **Why not fuse `score` and `select` into one single kernel?**
> At 131K–256K context, a single row produces 32K–64K block scores (`128–256 KiB`), far exceeding Apple GPU's `32 KiB` threadgroup memory. Maintaining a per-row streaming top-512 heap in TGEM would force 1-row threadgroups and forfeit the **8× key-bandwidth reuse** of 64-row tiling. Keeping `tiled64 score` + `32 MiB SLC-bounded batching` + `2-pass ballot select` is Pareto-optimal on M5.

---

## 4. Apple M5 / Metal 4 Hardware Findings (Including Negative Results)

1. **`M=96` 2-Pass Softmax Unroll Cliff**: Adding `#pragma unroll` to the 2-pass softmax loop on `GQA-12` (`M=96`) doubles per-thread register pressure and regresses M5 Pro prefill by **~12%** (`1.48× → 1.32×`). Keeping the loop non-unrolled with register-held `score_scale` avoids spilling completely.
2. **Direct Device `Q` Beats TGEM Staging for MPP `matmul2d`**: Feeding contiguous `device bfloat *` queries directly to `matmul2d` (staging only `tile.k` in TGEM) beats copying `q` into TGEM by **1.5×–2.0×** on `verify R=16` while capping `tiled64` TGEM at `24 KiB`.
3. **2D Sparse Grid Order & 8-Bit In-TGEM Sub-Passes**: Flattening sparse attention dispatch to `(splits * KV_HEADS, num_tiles, 1)` avoids Apple M5 3D-grid scheduling overhead; switching in-TGEM candidate radix refinement from 12-bit (`4096` bins) to 8-bit (`256` bins) cuts histogram zeroing by **16×** and turns even short-context (`8K`) indexing into a net win (`1.07×`).
4. **Honest Negative Roofline Findings (Measured & Discarded)**:
   - **`MXFP4` / `NVFP4` on M5 INT8 Prefill GEMM/MoE**: Empirically slower than Splash's 128-row BF16 staged GEMM (`14.09 ms` / `21.69 ms` vs `13.24 ms`). Unlike NVIDIA SM120 Blackwell (which has hardware `mma.sync.m16n8k64.kind::mxf4nvf4` Tensor Cores used by [ZenQSA](https://github.com/ZenCompute/ZenQSA)), Apple M5 has no hardware block-scaled FP4 MMA instruction, so per-thread codebook lookup + 16/32-element scale folding cannot amortize over 32-row INT8 tiles.
   - **`HyperConnection` `float4`/`bfloat4` Vectorization**: `combine_norm` and `mix` are already DRAM-bandwidth saturated on M5 Pro (`0.3%–7%` at 2048 rows and minor decode regression at `R=8/16`), so the experiment was cleanly discarded.

---

## 5. Complete Official Splash ABBA Benchmarks (Apple M5 Pro)

Measured inside [incoai/splash](https://github.com/incoai/splash) (`main` at `fff7d4e`, `dev/benchmarks/abba.py` R1/R2/R3/R4) running the full QSA layer (`project + pool + score + select + block_lists + sparse_attention + sparse_reduce`):

### `Qwen3.8-Flash-Next` (24Q / 2KV, `GQA=12`, 12 QSA layers)

| Phase & Shape (`--qsa indexer`) | Stock (ms) | **ZenQSA-Metal (ms)** | **Total Layer** | Indexer | Score | Select | Sparse Attn | ABBA Noise / Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| prefill `h=8K, R=64` | 0.765 | **0.573** | **1.34×** | 1.11× | 1.38× | 1.00× | 1.38× | 0.55% **pass** |
| prefill `h=32K, R=64` | 1.016 | **0.743** | **1.37×** | 1.44× | 1.83× | 1.14× | 1.40× | 1.17% **pass** |
| prefill `h=32K, R=2048` | 28.575 | **19.745** | **1.45×** | 1.76× | 2.40× | 1.01× | 1.44× | 15.02% |
| prefill `h=131K, R=512` | 10.780 | **6.937** | **1.55×** | 2.04× | 2.51× | 1.25× | 1.45× | 6.96% |
| prefill `h=131K, R=2048` | 42.274 | **25.434** | **1.66×** | 2.13× | 2.64× | 1.27× | 1.52× | *−202 ms/chunk across 12L* |
| prefill `h=258K, R=512` | 14.145 | **8.725** | **1.62×** | 2.02× | 2.66× | 1.06× | 1.44× | 7.88% |
| prefill `h=258K, R=2048` | 55.386 | **34.594** | **1.60×** | 2.06× | 2.73× | 1.08× | 1.48× | *−250 ms/chunk across 12L* |
| verify `h=32K, L=1, R=16` | 0.309 | **0.253** | **1.22×** | 1.03× | 1.00× | 1.06× | 1.28× | 0.31% **pass** |
| verify `h=131K, L=1, R=16` | 0.439 | **0.351** | **1.25×** | 1.14× | 1.16× | 1.16× | 1.27× | 0.18% **pass** |
| verify `h=131K, L=4, R=8` | 0.914 | **0.806** | **1.13×** | 1.03× | 1.01× | 1.13× | 1.08× | 0.85% **pass** |
| verify `h=131K, L=4, R=16` | 1.506 | **1.218** | **1.24×** | 1.32× | 1.39× | 1.22× | 1.23× | 1.05% **pass** |
| verify `h=258K, L=1, R=16` | 0.543 | **0.445** | **1.22×** | 1.23× | 1.27× | 1.23× | 1.19× | 0.28% **pass** |

### `Qwen4-35B-A3B` (16Q / 2KV, `GQA=8`, 10 QSA layers)

| Phase & Shape (`--qsa indexer`) | Stock (ms) | **ZenQSA-Metal (ms)** | **Total Layer** | Indexer | Score | Select | Sparse Attn | ABBA Noise / Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| prefill `h=32K, R=64` | 0.610 | **0.521** | **1.17×** | 1.44× | 1.84× | 1.13× | 1.13× | 0.08% **pass** |
| prefill `h=32K, R=512` | 3.812 | **3.120** | **1.22×** | 1.75× | 2.30× | 1.11× | 1.18× | 1.11% **pass** |
| prefill `h=131K, R=512` | 6.365 | **4.546** | **1.40×** | 2.04× | 2.51× | 1.25× | 1.16× | 4.49% **pass** |
| prefill `h=131K, R=2048` | 23.990 | **16.452** | **1.46×** | 2.16× | 2.66× | 1.30× | 1.19× | *−75 ms/chunk across 10L* |
| prefill `h=258K, R=64` | 1.341 | **0.967** | **1.39×** | 1.90× | 2.30× | 1.32× | 1.14× | 0.78% **pass** |
| prefill `h=258K, R=512` | 8.952 | **6.034** | **1.48×** | 1.95× | 2.54× | 1.07× | 1.17× | 2.53% **pass** |
| prefill `h=258K, R=2048` | 34.178 | **22.638** | **1.51×** | 2.02× | 2.66× | 1.07× | 1.27× | *−115 ms/chunk across 10L* |
| verify `h=32K, L=1, R=8` | 0.127 | **0.116** | **1.10×** | 1.03× | 1.06× | 1.03× | 1.04× | 1.54% **pass** |
| verify `h=32K, L=4, R=16` | 0.620 | **0.574** | **1.08×** | 1.15× | 1.14× | 1.23× | 1.07× | 2.28% **pass** |
| verify `h=258K, L=1, R=8` | 0.267 | **0.247** | **1.08×** | 1.05× | 0.98× | 1.28× | 1.07× | 1.73% **pass** |
| verify `h=258K, L=4, R=8` | 0.767 | **0.693** | **1.11×** | 1.28× | 1.32× | 1.24× | 0.99× | 2.22% **pass** |
| verify `h=258K, L=4, R=16` | 1.307 | **1.033** | **1.27×** | 1.49× | 1.60× | 1.28× | 1.06× | 1.27% **pass** |

*(In-process 3-way attribution for Part 1 alone confirmed zero regressions across all 36 `overlapping` cases: vectorized softmax alone is bit-for-bit identical and gives 1.04×–1.13× on Flash-Next / 1.01×–1.06× on Qwen4-35B; `q8q` adds 1.22×–1.35× on Flash-Next prefill and 1.07×–1.15× on Qwen4-35B prefill.)*

---

## 6. Complete Standalone Benchmark Suite (`make bench`, Apple M5 Pro)

### QSA Block Indexer (8K–256K, 100% Bit-Exact)

| Shape (`history, rows`) | Naive (ms) | **Optimized (ms)** | **Speedup** | Score | Select | Bitmap Digest |
|---|---:|---:|---:|---:|---:|---|
| prefill `h=8K, R=64` | 0.026 | **0.025** | **1.07×** | 1.34× | 0.69× | **EXACT** |
| prefill `h=32K, R=64` | 0.079 | **0.053** | **1.49×** | 1.96× | 0.77× | **EXACT** |
| prefill `h=32K, R=512` | 0.607 | **0.337** | **1.80×** | 2.13× | 0.87× | **EXACT** |
| prefill `h=131K, R=512` | 3.150 | **1.493** | **2.11×** | 3.22× | 1.39× | **EXACT** |
| prefill `h=131K, R=2048` | 11.816 | **6.807** | **1.74×** | 2.35× | 1.17× | **EXACT** |
| prefill `h=256K, R=512` | 6.040 | **4.020** | **1.50×** | 2.56× | 1.14× | **EXACT** |
| prefill `h=256K, R=2048` | 24.818 | **15.272** | **1.63×** | 2.29× | 1.20× | **EXACT** |
| verify `h=131K, R=8` | 0.081 | **0.075** | **1.08×** | 1.07× | 1.11× | **EXACT** |
| verify `h=131K, R=16` | 0.110 | **0.094** | **1.17×** | 1.18× | 1.16× | **EXACT** |
| verify `h=256K, R=16` | 0.317 | **0.234** | **1.35×** | 1.32× | 1.21× | **EXACT** |

### Full Standalone QSA Layer (`Indexer + BlockList + Sparse Attention + Reduce`)

| Model & Shape | Baseline (ms) | **ZenQSA-M4 (ms)** | **Speedup** | Indexer Share (`base → opt`) |
|---|---:|---:|---:|---|
| `Qwen4-35B (G8)` `h=32K, R=64` | 0.646 | **0.609** | **1.06×** | 12.2% → 8.8% |
| `Qwen4-35B (G8)` `h=131K, R=512` | 6.958 | **5.710** | **1.22×** | 39.0% → 26.2% |
| `Qwen4-35B (G8)` `h=131K, R=2048` | 31.849 | **20.589** | **1.55×** | 45.5% → 31.0% |
| `Qwen4-35B (G8)` `h=256K, R=2048` | 42.806 | **31.285** | **1.37×** | 62.2% → 48.7% |
| `FlashNext (G12)` `h=32K, R=64` | 0.996 | **0.939** | **1.06×** | 8.0% → 5.5% |
| `FlashNext (G12)` `h=131K, R=512` | 10.875 | **7.859** | **1.38×** | 35.3% → 24.0% |
| `FlashNext (G12)` `h=131K, R=2048` | 44.699 | **32.073** | **1.39×** | 30.0% → 19.8% |
| `FlashNext (G12)` `h=256K, R=2048` | 60.194 | **43.587** | **1.38×** | 42.6% → 34.4% |

---

## 7. Full Verification Matrix

- **Standalone (`make test`, 19/19 PASS, `-Wall -Wextra -Werror`)**:
  - `q8_vec` vs `q8_scalar`: **0 bit mismatches** across all `GQA-8` and `GQA-12` dense/sparse/growing-maxima/edge cases.
  - `q8q` vs FP64 CPU oracle: **`cosine = 0.999996–0.999997`** (`rel_l2 = 0.0026–0.0029`), exact `0` / `NaN` / `+Inf` propagation.
  - Block Indexer & Block-List Builder: **0 bitmap diffs**, **0 block-list diffs**, FP64 score max error `<= 2.2e-7`, plus all 4 adversarial select stress tests (`exact_tie_rank512`, `bin0_overflow_3200`, `all_zeros_global_tie`, `pass1_exact_all`).
- **Upstream Splash Verification**:
  - `make architecture-check`: **PASS** (`runtime/engine: 35321 / 35321` production line budget).
  - `qwen4-kernels`, `q8-flash-attention` (`q8_cosine = 0.99980–0.999998`), `paged-attention-plan` (bitwise `q8q_sparse_located == q8q_sparse`), `execution-plans`, `model-execution-plans`, `attention_sweep_cli.sh`: **ALL PASS**.
  - `kernel-selection --library build/splash.metallib`: **PASS** across all **1,422 pipelines** and **6,219,496 plans** of 15 Apple Silicon devices (**28/28** `attention-sweep --qsa indexer` output digests bit-exact across Part 2).
