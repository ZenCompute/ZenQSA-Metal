# Upstream Splash Integration Patches

This directory contains clean `git format-patch` commits and the accompanying RFC targeting upstream [**incoai/splash**](https://github.com/incoai/splash) (upstream PR: [incoai/splash#1088](https://github.com/incoai/splash/pull/1088), rebased and verified against **Splash 1.8.1** `main` at commit `2589261`, Apache License 2.0).

## Contents

- [`0001-qsa-q8q-sparse-attention.patch`](0001-qsa-q8q-sparse-attention.patch) — Part 1 (`6531b0b`): Enables INT8-query (`q8q`) QSA sparse attention on Apple10/11 (M5/M6) — including Splash 1.8.1's `_halves` verify splits (`partials + part * D` disjoint quantization slots and `locatedSplitPipeline_` wiring) — with register-held per-pass `score_scale` (+0 B TGEM), single pre-loop `mem_device` fence folded into Splash's 4-barrier overlapped schedule (preserving NVFP4 KV paths), and `vec<Score, 4>` / `float4` / `bfloat4` vectorized softmax.
- [`0002-qsa-block-indexer-tiling-and-2pass-select.patch`](0002-qsa-block-indexer-tiling-and-2pass-select.patch) — Part 2 (`553438b`): Accelerates the Qwen4 QSA Block Indexer with 64-row shared-key tiling (`2 × M=128` passes, direct device `q`, 8× less key DRAM bandwidth), block loops with uniform per-simdgroup page lookup, union-aliased lean verify kernels (`tree` at 16 KiB / `tree16` at 24 KiB), `kMinScoreGroups = 256` (saturating up to 80-core M3 Ultra GPUs at 32K), cache-bounded scoring batches, and 2-pass 12-bit (4096-bin) fused-ballot top-K selection with zero-loop 1-bin/thread TGEM refinement and `threshold[3]` race-free bin-count publication (preserving 1.8.1's `block_indexer_project_pool_tree` and sharded decode select). **100% bit-for-bit identical** output digests across all prefill and verify shapes (8K–258K).
- [`RFC.md`](RFC.md) — Upstream RFC with M5 Pro official ABBA benchmark tables, independent Apple9 M3 Ultra / 16-core M5 Pro validations, and 1.8.1 verification matrix.

## Applying to Splash

```bash
git clone https://github.com/incoai/splash.git
cd splash
git checkout 2589261  # Splash 1.8.1 (or current main if cleanly applicable)
git am /path/to/ZenQSA-Metal/patches/splash/0001-qsa-q8q-sparse-attention.patch \
       /path/to/ZenQSA-Metal/patches/splash/0002-qsa-block-indexer-tiling-and-2pass-select.patch
```

## Verification in Splash

```bash
make check-source
make -j build/splash.metallib build/engine-tests/production-and-test.metallib \
        build/engine-tests/qwen4-kernels build/engine-tests/paged-attention-plan \
        build/engine-tests/kernel-selection build/engine-tests/execution-plans \
        build/engine-tests/model-execution-plans build/engine-tests/attention-sweep
MTL_SHADER_VALIDATION=1 ./build/engine-tests/qwen4-kernels build/splash.metallib
./build/engine-tests/qwen4-kernels build/splash.metallib bitwise
MTL_SHADER_VALIDATION=1 ./build/engine-tests/paged-attention-plan build/engine-tests/production-and-test.metallib
./build/engine-tests/kernel-selection --library build/splash.metallib dev/tests/engine/kernel_selection_golden.txt
./build/engine-tests/execution-plans
./build/engine-tests/model-execution-plans
bash dev/tests/attention_sweep_cli.sh build/engine-tests/attention-sweep build/splash.metallib
```

## Attribution

All patches in `patches/splash/` are derivative works intended as upstream contributions to [incoai/splash](https://github.com/incoai/splash) under the Apache License 2.0. The standalone Metal 4 kernels and benchmark harness in `kernels/` and `src/` are self-contained clean-room implementations with zero Splash runtime dependency.
