# ZenQSA-Metal

**Fast long-context Qwen4 QSA kernels for Apple Silicon (Metal 4 / M3–M5)** — the Apple Silicon counterpart to [**ZenQSA**](https://github.com/ZenCompute/ZenQSA) (NVIDIA Blackwell RTX 5090 / [sgl-project/sglang#55960](https://github.com/sgl-project/sglang/pull/55960)), with standalone zero-dependency Metal 4 kernels and upstream integration for [**Splash**](https://github.com/incoai/splash) (upstream PR: [incoai/splash#1088](https://github.com/incoai/splash/pull/1088)).

<p align="center">
  <img src="assets/benchmark_m5_pro.png" alt="ZenQSA-Metal Apple M5 Pro End-to-End QSA Layer Benchmark Summary" width="100%" />
</p>

---

## Why ZenQSA-Metal?

When you feed a full codebase, long paper, or **128K–256K** conversation into local Qwen4 on a Mac, prefill slows down disproportionately — half the attention layer ends up spent just **searching past context** before attention even runs.

**ZenQSA-Metal** fixes both halves of Qwen4's sparse attention pipeline natively on Apple Silicon:

- **1.46×–1.66× faster long-context QSA layers** on Apple M5 Pro (**2×+ faster** context lookup), saving **115–250 ms per 2K chunk** at 256K context (`Qwen4-35B-A3B` & `Qwen3.8-Flash-Next`).
- **1.13×–1.27× faster speculative verify** at 131K–256K context.
- **Zero quality loss**: context block selection is **100% bit-for-bit identical** to stock Splash (`28/28` digests exact), and INT8-query sparse attention matches FP64 reference at **`0.999996+` cosine**.
- **Zero extra unified memory**: **+0 B** workspace and **+0 B** threadgroup memory overhead — ideal for 24 GB / 32 GB / 48 GB Macs.
- **M3 / M4 / M5 ready**: M5 (Apple10+) gets the full stack; M3/M4 (Apple9) immediately gets the bit-exact vectorized softmax and 2× tiled block indexer.

---

## What We Changed (30-Second Overview)

Qwen4's sparse attention layers run two stages: an **$O(N)$ Block Indexer** (finding the top-512 relevant 4-token blocks across history) followed by **$O(1)$ Sparse Attention** over those selected blocks.

1. **INT8-Query Sparse Attention (`q8q`) + Vectorized Softmax** — Quantizes queries to INT8 on the fly directly inside the existing partial buffer (**+0 B extra memory**), unlocking Apple M5's native INT8×INT8 matrix throughput (**1.81×** raw QK speedup) alongside bit-exact `float4`/`bfloat4` softmax vectorization.
2. **2× Faster Tiled Block Indexer + 2-Pass Top-K Select (100% Bit-Exact)** — Tiles 64 query rows across each shared 32-block key tile (**8× less key memory traffic**), keeps score batches inside cache (`<= 32 MiB`), and collapses 4-pass DRAM top-512 selection into a fused **2-pass** `simd_ballot` radix select.

> For full kernel internals, Apple M5 hardware findings (including honest negative results on MXFP4/NVFP4 prefill and HyperConnection vectorization), and the complete 24-row ABBA sweep, see [**`docs/ARCHITECTURE.md`**](docs/ARCHITECTURE.md).

---

## Baseline Comparisons (Apple M5 Pro, 48 GB, Metal 4)

### 1. End-to-End QSA Layer Inside Splash (`--qsa indexer`, Official ABBA)

Full QSA layer (`project + pool + score + select + block_lists + sparse_attention + reduce`), Stock `incoai/splash` (`main`) vs **ZenQSA-Metal**:

| Model | Workload | Stock Splash | **ZenQSA-Metal** | **Speedup** | Breakdown (`Indexer` / `Sparse Attn`) |
|---|---|---:|---:|---:|---|
| **`Qwen3.8-Flash-Next`** *(24Q/2KV, 12 QSA L)* | Prefill `8K, R=2048` | 20.38 ms | **14.24 ms** | **1.43×** | `1.37×` / `1.44×` |
| | Prefill `32K, R=2048` | 28.58 ms | **19.75 ms** | **1.45×** | `1.76×` / `1.44×` |
| | Prefill `131K, R=2048` | 42.27 ms | **25.43 ms** | **1.66×** | **`2.13×`** / **`1.52×`** *(−202 ms / 12L)* |
| | Prefill `258K, R=2048` | 55.39 ms | **34.59 ms** | **1.60×** | **`2.06×`** / **`1.48×`** *(−250 ms / 12L)* |
| | Verify `131K, L=4, R=16` | 1.51 ms | **1.22 ms** | **1.24×** | `1.32×` / `1.23×` |
| **`Qwen4-35B-A3B`** *(16Q/2KV, 10 QSA L)* | Prefill `32K, R=512` | 3.81 ms | **3.12 ms** | **1.22×** | `1.75×` / `1.18×` |
| | Prefill `131K, R=2048` | 23.99 ms | **16.45 ms** | **1.46×** | **`2.16×`** / `1.19×` *(−75 ms / 10L)* |
| | Prefill `258K, R=2048` | 34.18 ms | **22.64 ms** | **1.51×** | **`2.02×`** / **`1.27×`** *(−115 ms / 10L)* |
| | Verify `258K, L=4, R=16` | 1.31 ms | **1.03 ms** | **1.27×** | `1.49×` / `1.06×` |

### 2. Standalone Metal 4 Kernels (`make bench`, Zero Splash Dependency)

Reproducible directly on any M3/M4/M5 Mac without downloading model weights:

| Component & Shape | Baseline | **ZenQSA-Metal** | **Speedup** | Parity |
|---|---:|---:|---:|---|
| Block Indexer `32K, R=512` | 0.61 ms | **0.34 ms** | **1.80×** | **100% Bit-Exact** |
| Block Indexer `131K, R=512` | 3.15 ms | **1.49 ms** | **2.11×** | **100% Bit-Exact** |
| Block Indexer `256K, R=2048` | 24.82 ms | **15.27 ms** | **1.63×** | **100% Bit-Exact** |
| Full Standalone Layer (`Qwen4-35B`, `131K, R=2048`) | 31.85 ms | **20.59 ms** | **1.55×** | `0.999996` cos |
| Full Standalone Layer (`FlashNext`, `256K, R=2048`) | 60.19 ms | **43.59 ms** | **1.38×** | `0.999996` cos |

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
