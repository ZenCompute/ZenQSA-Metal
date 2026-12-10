#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate Apple M5 Pro benchmark summary figure for ZenQSA-Metal README."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "text.color": "#0F172A",
        }
    )

    fig, axes = plt.subplots(
        1, 3, figsize=(16.6, 5.4), dpi=260, gridspec_kw={"width_ratios": [1.14, 1.14, 1.10]}
    )
    fig.patch.set_facecolor("#FFFFFF")

    C_BASE = "#94A3B8"      # slate gray (stock Splash baseline)
    C_ATTN = "#60A5FA"      # sky blue (Sparse Attention)
    C_ZEN_BLUE = "#2563EB"  # vivid royal blue (ZenQSA-Metal Flash-Next / Block Indexer)
    C_ZEN_TEAL = "#0D9488"  # teal (ZenQSA-Metal Qwen4-35B-A3B)
    C_OTHER = "#E2E8F0"     # soft neutral gray (Proj / BlockList / Reduce)

    ctxs = ["8K", "32K", "131K", "258K"]
    x = np.arange(len(ctxs))
    w = 0.34
    gap = 0.03

    # ------------------------------------------------------------------
    # Panel A: Qwen3.8-Flash-Next (24Q/2KV, 12 QSA layers) Prefill R=2048
    # Measured vs Splash main (9075511, incl. #1041 4-barrier & #992 16 KiB tile)
    # ------------------------------------------------------------------
    ax = axes[0]
    ax.set_facecolor("#FFFFFF")
    fn_base = np.array([19.653, 26.983, 37.707, 50.844])
    fn_new = np.array([14.160, 18.228, 26.287, 33.921])

    b_base = ax.bar(x - w / 2 - gap / 2, fn_base, w, label="Stock Splash (main 9075511)", color=C_BASE, zorder=3)
    b_new = ax.bar(x + w / 2 + gap / 2, fn_new, w, label="ZenQSA-Metal (q8q + tiled idx)", color=C_ZEN_BLUE, zorder=3)

    for i in range(len(ctxs)):
        spd = fn_base[i] / fn_new[i]
        ax.text(
            b_base[i].get_x() + b_base[i].get_width() / 2,
            b_base[i].get_height() + 0.9,
            f"{fn_base[i]:.1f}",
            ha="center",
            va="bottom",
            fontsize=8.0,
            color="#475569",
        )
        ax.text(
            b_new[i].get_x() + b_new[i].get_width() / 2 + 0.02,
            b_new[i].get_height() + 0.9,
            f"{spd:.2f}×\n{fn_new[i]:.1f}ms",
            ha="center",
            va="bottom",
            fontsize=7.9,
            fontweight="bold",
            color="#1D4ED8",
            linespacing=1.08,
        )

    ax.set_title("Qwen3.8-Flash-Next (GQA-12) Prefill", fontsize=11.3, fontweight="bold", pad=10)
    ax.set_ylabel("QSA Layer Latency, R=2048 (ms, Lower is Better)", fontsize=9.2, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(ctxs, fontsize=9.8, fontweight="bold")
    ax.set_xlim(-0.55, 3.60)
    ax.set_ylim(0, 62.0)
    ax.yaxis.grid(True, linestyle="--", alpha=0.45, color="#CBD5E1", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#E2E8F0",
        fontsize=8.0,
        loc="upper left",
    )

    # ------------------------------------------------------------------
    # Panel B: Qwen4-35B-A3B (16Q/2KV, 10 QSA layers) Prefill R=2048
    # ------------------------------------------------------------------
    ax = axes[1]
    ax.set_facecolor("#FFFFFF")
    q4_base = np.array([9.829, 13.500, 22.448, 32.465])
    q4_new = np.array([8.448, 10.535, 15.658, 21.906])

    b_base2 = ax.bar(x - w / 2 - gap / 2, q4_base, w, label="Stock Splash (main 9075511)", color=C_BASE, zorder=3)
    b_new2 = ax.bar(x + w / 2 + gap / 2, q4_new, w, label="ZenQSA-Metal (q8q + tiled idx)", color=C_ZEN_TEAL, zorder=3)

    for i in range(len(ctxs)):
        spd = q4_base[i] / q4_new[i]
        ax.text(
            b_base2[i].get_x() + b_base2[i].get_width() / 2,
            b_base2[i].get_height() + 0.6,
            f"{q4_base[i]:.1f}",
            ha="center",
            va="bottom",
            fontsize=8.0,
            color="#475569",
        )
        ax.text(
            b_new2[i].get_x() + b_new2[i].get_width() / 2 + 0.02,
            b_new2[i].get_height() + 0.6,
            f"{spd:.2f}×\n{q4_new[i]:.1f}ms",
            ha="center",
            va="bottom",
            fontsize=7.9,
            fontweight="bold",
            color="#0F766E",
            linespacing=1.08,
        )

    ax.set_title("Qwen4-35B-A3B (GQA-8) Prefill", fontsize=11.3, fontweight="bold", pad=10)
    ax.set_ylabel("QSA Layer Latency, R=2048 (ms, Lower is Better)", fontsize=9.2, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(ctxs, fontsize=9.8, fontweight="bold")
    ax.set_xlim(-0.55, 3.60)
    ax.set_ylim(0, 40.5)
    ax.yaxis.grid(True, linestyle="--", alpha=0.45, color="#CBD5E1", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#E2E8F0",
        fontsize=8.0,
        loc="upper left",
    )

    # ------------------------------------------------------------------
    # Panel C: 258K Prefill (R=2048) Component Stacked Breakdown
    # ------------------------------------------------------------------
    ax = axes[2]
    ax.set_facecolor("#FFFFFF")
    arms = ["FlashNext\nStock", "FlashNext\nZenQSA", "Qwen4-35B\nStock", "Qwen4-35B\nZenQSA"]
    idx_ms = np.array([19.505, 10.346, 18.005, 9.670])
    attn_ms = np.array([30.835, 22.598, 14.328, 11.842])
    tot_ms = np.array([50.844, 33.921, 32.465, 21.906])
    other_ms = tot_ms - idx_ms - attn_ms

    x3 = np.array([0.0, 0.85, 2.05, 2.90])
    w3 = 0.62
    ax.bar(x3, other_ms, w3, label="Proj / BlockList / Reduce", color=C_OTHER, edgecolor="#CBD5E1", linewidth=0.7, zorder=3)
    ax.bar(x3, attn_ms, w3, bottom=other_ms, label="Sparse Attention (q8q: 1.21–1.36×)", color=C_ATTN, zorder=3)
    ax.bar(x3, idx_ms, w3, bottom=other_ms + attn_ms, label="Block Indexer (tiled+2pass: 1.86–1.89×)", color=C_ZEN_BLUE, zorder=3)

    for i, tot in enumerate(tot_ms):
        if i == 1:
            extra = f"\n(-{(1 - tot / tot_ms[0]) * 100:.1f}%)"
            col = "#1D4ED8"
        elif i == 3:
            extra = f"\n(-{(1 - tot / tot_ms[2]) * 100:.1f}%)"
            col = "#0F766E"
        else:
            extra = ""
            col = "#334155"
        ax.text(
            x3[i],
            tot + 0.8,
            f"{tot:.1f}ms{extra}",
            ha="center",
            va="bottom",
            fontsize=8.1,
            fontweight="bold",
            color=col,
            linespacing=1.08,
        )

    for i, (ix, at, ot) in enumerate(zip(idx_ms, attn_ms, other_ms)):
        ax.text(
            x3[i],
            ot + at + ix / 2,
            f"{ix:.1f}",
            ha="center",
            va="center",
            fontsize=7.9,
            color="#FFFFFF",
            fontweight="bold",
        )
        ax.text(
            x3[i],
            ot + at / 2,
            f"{at:.1f}",
            ha="center",
            va="center",
            fontsize=8.0,
            color="#0F172A",
            fontweight="bold",
        )

    ax.set_title("258K Layer Breakdown (Lower is Better)", fontsize=11.3, fontweight="bold", pad=10)
    ax.set_ylabel("Single QSA Layer Time (ms)", fontsize=9.2, fontweight="bold")
    ax.set_xticks(x3)
    ax.set_xticklabels(arms, fontsize=8.8, fontweight="bold")
    ax.set_xlim(-0.55, 3.45)
    ax.set_ylim(0, 64.0)
    ax.yaxis.grid(True, linestyle="--", alpha=0.45, color="#CBD5E1", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#E2E8F0",
        fontsize=7.6,
        loc="upper right",
    )

    fig.suptitle(
        "ZenQSA-Metal on Apple M5 Pro (48 GB, Metal 4) — Splash Official ABBA (--qsa indexer)  |  +0 B Memory  |  100% Bit-Exact Indexer  |  0.999996+ Cosine",
        fontsize=11.8,
        fontweight="bold",
        y=0.985,
        color="#0F172A",
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.935])

    out_path = Path(__file__).resolve().parent / "benchmark_m5_pro.png"
    fig.savefig(out_path, dpi=260, facecolor=fig.get_facecolor())
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
