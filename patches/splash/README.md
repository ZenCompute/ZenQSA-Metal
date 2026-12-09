# Upstream Splash Integration Patches

This directory contains clean `git format-patch` commits and the accompanying RFC targeting upstream [**incoai/splash**](https://github.com/incoai/splash) (tested against `main` at commit `fff7d4e`, Apache License 2.0).

## Contents

- [`0001-qsa-q8q-sparse-attention.patch`](0001-qsa-q8q-sparse-attention.patch) — Part 1: Enables INT8-query (`q8q`) QSA sparse attention on Apple10/11 (M5/M6) with register-held per-pass `score_scale` (+0 B TGEM), step-0 overlapped `mem_device` fence, and `vec<Score, 4>` / `float4` / `bfloat4` vectorized softmax (which also accelerates Apple9 M3/M4 bit-exactly).
- [`0002-qsa-block-indexer-tiling-and-2pass-select.patch`](0002-qsa-block-indexer-tiling-and-2pass-select.patch) — Part 2: Accelerates the Qwen4 QSA Block Indexer with 64-row shared-key tiling (`2 × M=128` passes, direct device `q`, 8× less key DRAM bandwidth), block loops with uniform per-simdgroup page lookup, lean verify kernels (`tree` / `tree16`), cache-bounded scoring batches, and 2-pass 12-bit (4096-bin) fused-ballot top-K selection. **100% bit-for-bit identical** output digests across all prefill and verify shapes (8K–256K).
- [`RFC.md`](RFC.md) — Ready-to-post RFC with full M5 Pro official ABBA benchmark tables, verification matrix, and merge scoping questions.

## Applying to Splash

```bash
git clone https://github.com/incoai/splash.git
cd splash
git checkout fff7d4e  # or current main if cleanly applicable
git am /path/to/ZenQSA-Metal/patches/splash/0001-qsa-q8q-sparse-attention.patch \
       /path/to/ZenQSA-Metal/patches/splash/0002-qsa-block-indexer-tiling-and-2pass-select.patch
```

## Verification in Splash

```bash
make architecture-check
make -j
./build/qwen4-kernels
./build/q8-flash-attention
./build/paged-attention-plan
./build/kernel-selection --library build/splash.metallib dev/tests/engine/kernel_selection_golden.txt
```

## Attribution

All patches in `patches/splash/` are derivative works intended as upstream contributions to [incoai/splash](https://github.com/incoai/splash) under the Apache License 2.0. The standalone Metal 4 kernels and benchmark harness in `kernels/` and `src/` are self-contained clean-room implementations with zero Splash runtime dependency.
