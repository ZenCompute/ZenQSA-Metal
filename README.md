# ZenQSA-Metal

**Fast long-context Qwen4 QSA kernels for Apple Silicon (Metal 4 / M3–M5)** — the Apple Silicon counterpart to [**ZenQSA**](https://github.com/ZenCompute/ZenQSA) (NVIDIA Blackwell RTX 5090 / [sgl-project/sglang#55960](https://github.com/sgl-project/sglang/pull/55960)), with standalone zero-dependency Metal 4 kernels and upstream integration for [**Splash**](https://github.com/incoai/splash) (upstream PR: [incoai/splash#1088](https://github.com/incoai/splash/pull/1088)).

<p align="center">
  <img src="assets/benchmark_m5_pro.png" alt="ZenQSA-Metal Apple M5 Pro End-to-End QSA Layer Benchmark Summary" width="100%" />
</p>

---

## Why ZenQSA-Metal?

When you feed a full codebase, long paper, or **128K–256K** conversation into local Qwen4 on a Mac, prefill slows down disproportionately — half the attention layer ends up spent just **searching past context** before attention even runs.

**ZenQSA-Metal** fixes both halves of Qwen4's sparse attention pipeline natively on Apple Silicon:

- **1.43×–1.50× faster long-context QSA layers** on Apple M5 Pro vs latest Splash `main` (`9075511`), with **1.86×–2.03× faster** context lookup — saving **106–203 ms per 2K chunk** at 258K context (`Qwen4-35B-A3B` & `Qwen3.8-Flash-Next`).
- **1.08×–1.18× faster speculative verify** at 131K–258K context (`L=1/4, R=8/16`).
- **Zero quality loss**: context block selection is **100% bit-for-bit identical** to stock Splash (`list_entries` & digests exact under Metal Shader Validation), and INT8-query sparse attention matches FP64 reference at **`0.999996+` cosine**.
- **Zero extra unified memory**: **+0 B** workspace and **+0 B** threadgroup memory overhead (with union-aliased `16 KiB` / `24 KiB` verify score tiles) — ideal for 24 GB / 32 GB / 48 GB Macs.
- **Community & production verified (M3 Ultra + 16/20-core M5 Pro + Splash 1.8.1)**: Independently validated on an **80-core M3 Ultra** (`0/195` concurrent stress failures, `5/5` bit-exact 131K `Qwen4-35B-A3B` `decode-profile` digests, `−1.4% to −4.4%` layer latency), a **16-core M5 Pro** (`1.43×–1.47×` prefill, cosine `0.999995`), and deployed in production on **Splash 1.8.1** for `Qwen4-35B-A3B`.

---

## What We Changed (30-Second Overview)

Qwen4's sparse attention layers run two stages: an **$O(N)$ Block Indexer** (finding the top-512 relevant 4-token blocks across history) followed by **$O(1)$ Sparse Attention** over those selected blocks.

1. **INT8-Query Sparse Attention (`q8q`) + 4-Barrier Overlap & Vectorized Softmax** — Quantizes queries to INT8 on the fly directly inside the existing partial buffer (**+0 B extra memory**), folding the one-time `mem_device` fence into the single pre-loop barrier alongside 4-barrier overlapped metadata loading to unlock Apple M5's native INT8×INT8 matrix throughput (**1.81×** raw QK speedup) and bit-exact `float4`/`bfloat4` softmax vectorization.
2. **~2× Faster Tiled Block Indexer + 2-Pass Top-K Select (100% Bit-Exact)** — Tiles 64 query rows across each shared 32-block key tile (**8× less key memory traffic**), keeps `verify8`/`verify16` tiles compact via union-aliased TGEM (`16 KiB` / `24 KiB`) with `kMinScoreGroups = 256` to saturate up to 80-core Ultra GPUs at 32K, bounds score batches inside cache (`<= 32 MiB`), and collapses 4-pass DRAM top-512 selection into a fused **2-pass** `simd_ballot` radix select with zero-loop 1-bin/thread TGEM refinement.

> For full kernel internals, Apple M5 hardware findings (including honest negative results on MXFP4/NVFP4 prefill and HyperConnection vectorization), complete M5 Pro ABBA tables, and the independent M3 Ultra breakdown, see [**`docs/ARCHITECTURE.md`**](docs/ARCHITECTURE.md).

---

## Baseline Comparisons

### 1. End-to-End QSA Layer Inside Splash (Apple M5 Pro, `--qsa indexer`, Official ABBA)

Full QSA layer (`project + pool + score + select + block_lists + sparse_attention + reduce`), latest Stock `incoai/splash` (`main` at `9075511`, already including 4-barrier overlap & 16 KiB aliased score tiles) vs **ZenQSA-Metal**:

| Model | Workload | Stock Splash | **ZenQSA-Metal** | **Speedup** | Breakdown (`Indexer` / `Sparse Attn`) |
|---|---|---:|---:|---:|---|
| **`Qwen3.8-Flash-Next`** *(24Q/2KV, 12 QSA L)* | Prefill `8K, R=2048` | 19.65 ms | **14.16 ms** | **1.39×** | `1.33×` / `1.40×` |
| | Prefill `32K, R=2048` | 26.98 ms | **18.23 ms** | **1.48×** | **`1.95×`** / **`1.51×`** |
| | Prefill `131K, R=2048` | 37.71 ms | **26.29 ms** | **1.43×** | **`1.96×`** / **`1.39×`** *(−137 ms / 12L)* |
| | Prefill `258K, R=2048` | 50.84 ms | **33.92 ms** | **1.50×** | **`1.89×`** / **`1.36×`** *(−203 ms / 12L)* |
| | Verify `258K, L=1, R=8` | 0.344 ms | **0.311 ms** | **1.11×** | `1.06×` / `1.14×` |
| **`Qwen4-35B-A3B`** *(16Q/2KV, 10 QSA L)* | Prefill `32K, R=2048` | 13.50 ms | **10.54 ms** | **1.28×** | `1.81×` / `1.20×` |
| | Prefill `131K, R=2048` | 22.45 ms | **15.66 ms** | **1.43×** | **`2.03×`** / `1.22×` *(−68 ms / 10L)* |
| | Prefill `258K, R=2048` | 32.47 ms | **21.91 ms** | **1.48×** | **`1.86×`** / `1.21×` *(−106 ms / 10L)* |
| | Verify `258K, L=4, R=16` | 1.283 ms | **1.088 ms** | **1.18×** | `1.30×` *(L=4 R=8 idx)* / `1.03×` |

### 2. Independent Community Validation (M3 Ultra, 16-Core M5 Pro & Production)

Independently tested on [incoai/splash#1088](https://github.com/incoai/splash/pull/1088) across three independent setups:

- **80-Core Apple M3 Ultra (512 GB, Apple9)** — `@CarloArpini` ([post-fix verification](https://github.com/incoai/splash/pull/1088#issuecomment-7614156763)): On Apple9 (`q8q` off, testing vectorized softmax + tiled/2-pass Block Indexer alone), **`0/195` failures** under concurrent 131K load + **Metal Shader Validation PASS**, **`5/5` bit-exact** 131K `Qwen4-35B-A3B` end-to-end `decode-profile` runs matching `main` (`3.00` tok/cycle), and **−1.4% to −4.4%** faster QSA layers on Flash-Next (`−0.6% to −4.0%` on Qwen4 NVFP4 KV; indexer up to **−10%** at 128K–252K).
- **16-Core Apple M5 Pro (Apple10)** — `@pseudobacon` ([independent review](https://github.com/incoai/splash/pull/1088#issuecomment-7648697220)): `948/948` `q8_flash_attention` assertions pass (`cosine = 0.999995`), reproducing **`1.471×`** on `Qwen3.8-Flash-Next` 131K prefill (`44.51 → 30.26 ms`), **`1.430×`** on `Qwen4-35B-A3B` 131K prefill (`26.88 → 18.80 ms`), and up to **`1.152×`** on verify.
- **Production Splash 1.8.1** — `@kelvincht` ([1.8.1 integration](https://github.com/incoai/splash/pull/1088#issuecomment-7672545848)): Running PR `#1088` in production on Splash 1.8.1 for `Qwen4-35B-A3B` (now cleanly rebased onto `2589261` with `_halves` verify split support).

### 3. Standalone Metal 4 Kernels (`make bench`, Apple M5 Pro, Zero Splash Dependency)

Reproducible directly on any M3/M4/M5 Mac without downloading model weights:

| Component & Shape | Baseline | **ZenQSA-Metal** | **Speedup** | Parity |
|---|---:|---:|---:|---|
| Block Indexer `32K, R=512` | 0.58 ms | **0.34 ms** | **1.71×** | **100% Bit-Exact** |
| Block Indexer `131K, R=2048` | 10.75 ms | **6.00 ms** | **1.79×** | **100% Bit-Exact** |
| Block Indexer `256K, R=2048` | 23.43 ms | **15.05 ms** | **1.56×** | **100% Bit-Exact** |
| Block Indexer Verify `131K, R=16` | 0.122 ms | **0.084 ms** | **1.46×** | **100% Bit-Exact** |
| Full Standalone Layer (`Qwen4-35B`, `131K, R=2048`) | 27.17 ms | **18.63 ms** | **1.46×** | `0.999996` cos |
| Full Standalone Layer (`FlashNext`, `131K, R=2048`) | 38.46 ms | **27.96 ms** | **1.38×** | `0.999996` cos |

---

## Quick Start

### 1. Run Standalone Tests & Benchmarks (Zero Model Weights)

Requires an Apple Silicon Mac with Metal 4 toolchain (tested on Apple M5 Pro, macOS 27.2 / `MACOS_MIN=26.4`).

```bash
git clone https://github.com/ZenCompute/ZenQSA-Metal.git
cd ZenQSA-Metal

# Compile Metal 4 kernels (-O3 -Werror) & run 19 FP64 CPU oracle / adversarial tests
make test

# Run interleaved 8K–256K GPU benchmark suite
make bench
```

### 2. Apply to Upstream Splash

```bash
git clone https://github.com/incoai/splash.git
cd splash
git am /path/to/ZenQSA-Metal/patches/splash/0001-qsa-q8q-sparse-attention.patch \
       /path/to/ZenQSA-Metal/patches/splash/0002-qsa-block-indexer-tiling-and-2pass-select.patch
make architecture-check && make -j
```

See [`patches/splash/README.md`](patches/splash/README.md) and [`patches/splash/RFC.md`](patches/splash/RFC.md) for the full upstream RFC and verification checklist.

---

## Repository Structure

```text
ZenQSA-Metal/
├── assets/             # M5 Pro benchmark chart + reproducible plot script
├── docs/
│   └── ARCHITECTURE.md # Deep Metal 4 design, M5 hardware findings, full ABBA tables
├── kernels/            # Self-contained Metal 4 MPP sparse attention & block indexer kernels
├── src/                # Standalone FP64 CPU oracle verifier & 8K–256K benchmark harness
├── patches/splash/     # Clean git format-patch commits + RFC targeting incoai/splash
├── Makefile
└── LICENSE             # Apache-2.0
```

---

## ZenCompute Ecosystem & Attribution

Part of [**ZenCompute**](https://github.com/ZenCompute) — *hardware × model co-design across NVIDIA Blackwell & Apple Silicon*:
- [**ZenQSA**](https://github.com/ZenCompute/ZenQSA) ([sgl-project/sglang#55960](https://github.com/sgl-project/sglang/pull/55960)) — SM120 Blackwell CUDA in-place NVFP4 QSA sparse prefill kernels (`3.44×–3.90×` QSA speedup).
- [**ZenQwen-4**](https://github.com/ZenCompute/ZenQwen-4) — one-command RTX 5090 SGLang accelerator combining ZenQSA + ZenMoE.
- [**ZenMoE**](https://github.com/ZenCompute/ZenMoE) ([sgl-project/sglang#56196](https://github.com/sgl-project/sglang/pull/56196)) — unified SM120 NVFP4 SwiGLU MoE kernel.
- [**Splash**](https://github.com/incoai/splash) (Apache-2.0) — Apple Silicon Metal 4 LLM inference engine; `patches/splash/` provides upstream contribution patches targeting `incoai/splash`.

## License

Apache License 2.0. See [LICENSE](LICENSE).
