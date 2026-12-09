# ZenQSA-Metal

**End-to-end Apple Silicon Metal 4 MPP kernels for Qwen4 QSA (Sparse Attention + Block Indexer)** — the Apple Silicon counterpart to [**ZenQSA**](https://github.com/ZenCompute/ZenQSA) (NVIDIA Blackwell SM120 / [sgl-project/sglang#55960](https://github.com/sgl-project/sglang/pull/55960)), with self-contained standalone Metal 4 kernels, an FP64 CPU verification oracle, an 8K–256K benchmark harness, and ready-to-apply upstream patches & RFC for [**incoai/splash**](https://github.com/incoai/splash).

<p align="center">
  <img src="assets/benchmark_m5_pro.png" alt="ZenQSA-Metal Apple M5 Pro End-to-End QSA Layer Benchmark Summary" width="100%" />
</p>

> **Why It Matters (TL;DR)**
> - **Long-context Qwen4 on Mac stops getting sluggish at 128K–256K**: feeding an entire repository or long document into local Qwen4 speeds up context lookup by **2×+** and full sparse-attention layers by **1.46×–1.66×** on M5 Pro (saving **115–250 ms per 2K chunk** at 256K).
> - **Zero quality trade-off**: context selection is **100% bit-for-bit identical** to baseline, and INT8-query attention matches FP64 reference at **`0.999996+` cosine**.
> - **Zero extra unified memory**: **+0 B** workspace and **+0 B** threadgroup memory overhead (friendly to 24–48 GB Macs); M5 gets the full stack while M3/M4 Macs immediately benefit from the vectorized softmax and tiled 2-pass indexer.

On Apple M5 Pro (20-core GPU, 48 GB unified memory, macOS 27.2, Metal 4), **ZenQSA-Metal** accelerates full Qwen4 QSA attention layers inside Splash (`--qsa indexer`, official interleaved ABBA) by **1.34×–1.66×** on **`Qwen3.8-Flash-Next`** (24Q/2KV, 12 QSA layers, saving up to **−250 ms/chunk** at 256K context) and **1.17×–1.51×** on **`Qwen4-35B-A3B`** (16Q/2KV, 10 QSA layers, saving up to **−115 ms/chunk**), with **100% bit-exact** Block Indexer output digests across all prefill and speculative-verify shapes (8K–256K) and **0.999996+** FP64 cosine parity on INT8-query (`q8q`) sparse attention.

---

## Key Ideas & Architecture

Qwen4's sparse full-attention (QSA) layers (`Qwen4-35B-A3B`: 16Q/2KV `GQA=8`, `head_dim=256`; `Qwen3.8-Flash-Next`: 24Q/2KV `GQA=12`, `head_dim=256`) combine an $O(N)$ 4-head ReLU **Block Indexer** (selecting the top-512 4-token blocks = 2,048 tokens + causal tail) with $O(1)$ **Tile-Union Sparse Paged Attention**. Profiling full QSA layers from 8K to 256K on Apple M5 Pro reveals two complementary bottlenecks — sparse attention dominates at 8K–64K, while the Block Indexer grows linearly to **38–62%** of total layer time at 131K–256K.

ZenQSA-Metal addresses both halves with two clean, composable Metal 4 MPP components:

### Part 1 — INT8-Query (`q8q`) Sparse Attention + Vectorized Softmax ([`kernels/qsa_sparse_attention.metal`](kernels/qsa_sparse_attention.metal))
1. **On-the-Fly Per-Row INT8 Query Quantization (`q8q`, +0 B Workspace & +0 B TGEM)**:
   - Quantizes BF16 queries across the 4 softmax lanes of each fused row (64 dims/lane for `D=256`) directly into the split's `partials` buffer before the KV step loop (reusing `M × D` bytes of the `4 × M × D` FP32 partial slot — zero extra workspace allocation).
   - Stores each pass's per-row dequantization `score_scale` in thread registers (**+0 B threadgroup memory**: `21,584 B` for `GQA-8`, `28,112 B` for `GQA-12`) and folds the one-time `mem_device` visibility fence into step 0's existing pre-QK barrier.
   - Executes `int8_t × int8_t -> int` MPP `matmul2d` on Apple10+ (M5/M6) GPUs (**1.81×** faster raw QK throughput than `bfloat × int8_t -> float`: `3.58 ms` vs `6.48 ms` for `M=96, N=32, D=256`).
2. **Bit-Exact Vectorized Softmax & Register-Aware `M=96` Scheduling**:
   - Vectorizes `qsa_sparse_softmax_lane` to `vec<Score, 4>` / `float4` / `bfloat4` (**100% bit-for-bit identical** to scalar softmax on `q8`, also accelerating Apple9 M3/M4 GPUs).
   - Uses an unbranched single-pass softmax on `M=64` (`GQA-8`) and a deliberately **non-unrolled** 2-pass loop on `M=96` (`GQA-12`), plus Splash's 2D dispatch grid `(splits * KV_HEADS, num_tiles, 1)` to preserve full M5 occupancy.

### Part 2 — 64-Row Shared-Key Tiled Block Indexer + 2-Pass 12-Bit Fused-Ballot Select ([`kernels/qsa_block_indexer.metal`](kernels/qsa_block_indexer.metal))
1. **64-Row Shared-Key Prefill Tiling (`qsa_indexer_score_tiled64`, 8× Less Key Bandwidth)**:
   - Replaces the naive `8 rows × 32 blocks` staged-Q score kernel with two 32-row (`M=128, N=32, D=128`) MPP `matmul2d` passes sharing each staged 32-block key tile (**8× reduction in pooled-key DRAM traffic**, `24,576 B` TGEM).
   - Reads contiguous `device bfloat *` queries directly in `matmul2d` (no query-staging copy or TGEM bloat), loops over up to 8 consecutive 32-block steps per threadgroup, resolves one uniform page-table entry per simdgroup (zero extra barrier), and reduces the 4 indexer heads in `float4` chunks.
   - Uses separate lean verify pipelines (`qsa_indexer_score_verify8` and `qsa_indexer_score_verify16`) so each compiles a single `matmul2d` geometry without cross-path register bloat.
2. **Cache-Bounded Batching + 2-Pass 12-Bit Fused-Ballot Select (`qsa_indexer_select_2pass`, 100% Bit-Exact)**:
   - Caps each `score → select` batch working set to `32 MiB` (`8M` floats) so `scores` remain cache-resident at 131K–256K.
   - Pass 1 computes a 12-bit (`4096`-bin, 16 KiB) histogram over non-negative ReLU FP32 scores.
   - Pass 2 fuses bitmap emission and candidate gathering in a single DRAM read: emits all strictly-above bitmap words (and the causal tail bit) via `simd_ballot` while collecting `bin0`'s `(score, block)` pairs into TGEM (`<= 1920` candidates, `31,792 B < 32 KiB`). Remaining radix refinement runs entirely in TGEM using 8-bit (256-bin) sub-passes (`16×` fewer histogram clears), OR-ing winning `bin0` bits directly into the bitmap.
   - Preserves a deterministic exact fallback whenever `bin0 > 1920` or an exact score tie lands at rank `512` (breaking ties toward earlier blocks — **100% bit-for-bit identical** to FP64 CPU reference and naive multi-pass radix select).

---

## Benchmarks on Apple M5 Pro (20-Core GPU, 48 GB, macOS 27.2, Metal 4)

### 1. End-to-End Splash Official ABBA Benchmarks (`--qsa indexer`, Stock `main` vs Parts 1+2)

Measured inside [incoai/splash](https://github.com/incoai/splash) (`main` at `fff7d4e`, `dev/benchmarks/abba.py` R1/R2/R3/R4) running the full QSA layer (`project + pool + score + select + block_lists + sparse_attention + sparse_reduce`):

#### `Qwen3.8-Flash-Next` (24Q / 2KV, `GQA=12`, 12 QSA layers)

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

#### `Qwen4-35B-A3B` (16Q / 2KV, `GQA=8`, 10 QSA layers)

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

*(In-process 3-way attribution for Part 1 alone confirmed zero regressions across all 36 `overlapping` cases: vectorized softmax alone is bit-for-bit identical and yields 1.04×–1.13× on Flash-Next and 1.01×–1.06× on Qwen4-35B; `q8q` adds 1.22×–1.35× on Flash-Next prefill and 1.07×–1.15× on Qwen4-35B prefill.)*

### 2. Standalone Metal 4 Kernel Benchmarks (`make bench`, Zero Splash Dependency)

Measured via `./build/bench_qsa_metal build/zen_qsa.metallib` (interleaved rounds, `MTLCommandBuffer` GPU timestamps, bit-exact digest assertion on every indexer shape):

#### QSA Block Indexer (8K–256K, 100% Bit-Exact)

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

#### Full Standalone QSA Layer (`Indexer + BlockList + Sparse Attention + Reduce`)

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

> **Why is `q8q` 1.45×–1.52× in Splash vs 1.08×–1.16× in minimal standalone sparse attention?**
> Raw MPP `QK` (`M=96, N=32, D=256`) on M5 Pro is **1.81×** faster in `int8 × int8 → int` (`3.58 ms`) than `bfloat × int8 → float` (`6.48 ms`). In our minimal standalone kernel (flat KV buffers, no 8-lane page table, KV extent decoding, or speculative-tree masks), `PV` (`bfloat × int8 → float`) + gather accounts for ~70% of step time, so `q8q` yields ~1.08×–1.16× over minimal `q8`. In full production Splash (which carries 8 lane page tables, extent addressing, and verify-tree state), `BF16-Q` (`attention_q8_sparse_kv2_g12_vt`) hits an M5 register-pressure cliff (`30.8 ms` at `h=131K R=2048`), whereas `INT8-Q` (`q8q`) drops straight down to standalone `q8q` throughput (`20.3 ms`, **1.52×**).

### 3. Verification & Numerical Parity

- **Standalone (`make test`, 19/19 PASS, 0 warnings with `-Wall -Wextra -Werror`)**:
  - `q8_vec` vs `q8_scalar`: **0 bit mismatches** across all `GQA-8` and `GQA-12` dense/sparse/growing-maxima/edge cases.
  - `q8q` vs FP64 CPU oracle: **`cosine = 0.999996–0.999997`** (`rel_l2 = 0.0026–0.0029`), clean `0` / `NaN` / `+Inf` row propagation.
  - Block Indexer & Block-List Builder: **0 bitmap diffs**, **0 block-list diffs**, FP64 score max error `<= 2.2e-7` across prefill, ragged tails, `verify8`/`verify16`, 128K history, plus all 4 adversarial select stress tests (`exact_tie_rank512`, `bin0_overflow_3200`, `all_zeros_global_tie`, `pass1_exact_all`).
- **Upstream Splash Verification Matrix**:
  - `make architecture-check`: **PASS** (`runtime/engine: 35321 / 35321` production line budget).
  - `qwen4-kernels`, `q8-flash-attention` (`q8_cosine = 0.99980–0.999998`), `paged-attention-plan` (bitwise `q8q_sparse_located == q8q_sparse`), `execution-plans`, `model-execution-plans`, `attention_sweep_cli.sh`: **ALL PASS**.
  - `kernel-selection --library build/splash.metallib`: **PASS** across all **1,422 pipelines** and **6,219,496 plans** of 15 Apple Silicon devices (28/28 `attention-sweep --qsa indexer` output digests bit-exact across Part 2).

---

## Apple M5 / Metal 4 Hardware Findings (Including Negative Results)

1. **`M=96` 2-Pass Softmax Unroll Cliff**: Adding `#pragma unroll` to the 2-pass softmax loop on `GQA-12` (`M=96`) doubles per-thread register pressure and regresses M5 Pro prefill by **~12%** (`1.48× → 1.32×`). Keeping a non-unrolled loop for `TwoSoftmaxPasses` (`M=96`) with register-held `score_scale` (`+0 B` TGEM) avoids any spill.
2. **Direct Device `Q` Beats TGEM Staging for MPP `matmul2d`**: Feeding contiguous `device bfloat *` queries directly to `matmul2d` (staging only the shared `tile.k` in TGEM) beats copying `q` into TGEM by **1.5×–2.0×** on `verify R=16` while keeping TGEM at `24 KiB` for `tiled64` prefill.
3. **2D Sparse Grid Order & 8-Bit In-TGEM Radix Sub-Passes**: Flattening sparse attention's dispatch to `(splits * KV_HEADS, num_tiles, 1)` avoids Apple M5 3D-grid scheduling penalties; using 12-bit (`4096`-bin) Pass 1 over DRAM followed by 8-bit (`256`-bin) sub-passes inside TGEM cuts histogram clearing by **16×** and turns even short-context (`8K`) indexing into a net win.
4. **Honest Negative Roofline Findings (Measured & Discarded)**:
   - **`MXFP4` / `NVFP4` on M5 INT8 Prefill GEMM/MoE**: Empirically slower than Splash's 128-row BF16 staged GEMM (`14.09 ms` / `21.69 ms` vs `13.24 ms`) because per-thread codebook lookup + 16/32-element scale folding cannot amortize over M5's 32-row INT8 tiles. Unlike NVIDIA SM120 Blackwell (which has hardware `mma.sync.m16n8k64.kind::mxf4nvf4` Tensor Cores exploited by [ZenQSA](https://github.com/ZenCompute/ZenQSA)), Apple M5 has no hardware FP4 block-scaled MMA instruction.
   - **`HyperConnection` `float4`/`bfloat4` Vectorization**: `combine_norm` and `mix` are already DRAM-bandwidth saturated on M5 Pro (`0.3%–7%` at 2048 rows and minor regression on 8/16-row decode), so the change was discarded.

---

## Repository Layout

```text
ZenQSA-Metal/
├── assets/
│   ├── benchmark_m5_pro.png         # Hero 3-panel M5 Pro benchmark comparison chart
│   └── plot_benchmarks.py           # Reproducible Matplotlib script for benchmark_m5_pro.png
├── kernels/
│   ├── qsa_types.h                  # Shared Metal 4 / C++20 ABI & QSA geometry constants
│   ├── qsa_sparse_attention.metal   # Standalone Metal 4 MPP sparse attention (q8_scalar, q8_vec, q8q, reduce)
│   └── qsa_block_indexer.metal      # Standalone Metal 4 MPP block indexer (naive, tiled64, verify8/16, 2-pass select, block lists)
├── src/
│   ├── qsa_host_common.h            # Shared Metal 4 device/pipeline loader & dispatch helpers
│   ├── test_qsa_metal.mm            # Standalone FP64 CPU oracle & adversarial bit-exact verification suite
│   └── bench_qsa_metal.mm           # Interleaved GPU benchmark suite (8K–256K)
├── patches/splash/
│   ├── 0001-qsa-q8q-sparse-attention.patch
│   ├── 0002-qsa-block-indexer-tiling-and-2pass-select.patch
│   ├── RFC.md                       # Ready-to-post upstream RFC for incoai/splash
│   └── README.md                    # Instructions for applying and verifying patches in Splash
├── Makefile
├── LICENSE                          # Apache-2.0
└── README.md
```

---

## Quick Start

### Requirements
- Apple Silicon Mac with Metal 4 toolchain (tested on Apple M5 Pro, macOS 27.2 / Xcode Metal Toolchain 27B47; minimum deployment target `MACOS_MIN=26.4`).
- `q8_vec` and the tiled 2-pass Block Indexer benefit both **Apple9 (M3/M4)** and **Apple10+ (M5/M6)**; `q8q` targets **Apple10+ (M5/M6)** INT8 MatMul hardware.

### Run Standalone Verification & Benchmarks (Zero Model Weights Required)

```bash
git clone https://github.com/ZenCompute/ZenQSA-Metal.git
cd ZenQSA-Metal

# Compile Metal 4 kernels (-std=metal4.0 -O3 -Werror) & run FP64 CPU oracle tests
make test

# Run interleaved 8K–256K GPU benchmark suite
make bench
```

### Apply to Upstream Splash

See [`patches/splash/README.md`](patches/splash/README.md) and [`patches/splash/RFC.md`](patches/splash/RFC.md):

```bash
git clone https://github.com/incoai/splash.git
cd splash
git am /path/to/ZenQSA-Metal/patches/splash/0001-qsa-q8q-sparse-attention.patch \
       /path/to/ZenQSA-Metal/patches/splash/0002-qsa-block-indexer-tiling-and-2pass-select.patch
make architecture-check && make -j
```

---

## Related Work & Acknowledgments

Part of [**ZenCompute**](https://github.com/ZenCompute) — *hardware × model co-design across NVIDIA Blackwell & Apple Silicon*:
- [**ZenQSA**](https://github.com/ZenCompute/ZenQSA) ([sgl-project/sglang#55960](https://github.com/sgl-project/sglang/pull/55960)) — companion SM120 Blackwell CUDA in-place NVFP4 QSA sparse prefill kernels (`3.44×–3.90×` QSA speedup, `−11%` to `−12.4%` end-to-end TTFT).
- [**ZenQwen-4**](https://github.com/ZenCompute/ZenQwen-4) — one-command RTX 5090 SGLang accelerator combining ZenQSA + ZenMoE.
- [**ZenMoE**](https://github.com/ZenCompute/ZenMoE) ([sgl-project/sglang#56196](https://github.com/sgl-project/sglang/pull/56196)) — unified SM120 NVFP4 SwiGLU MoE kernel.
- [**Splash**](https://github.com/incoai/splash) (Apache License 2.0) — Apple Silicon Metal 4 LLM inference engine whose QSA architecture, paged INT8 KV design, and verification methodology inspired this work; `patches/splash/` provides upstream contribution patches targeting `incoai/splash`.

## License

Apache License 2.0. See [LICENSE](LICENSE).
