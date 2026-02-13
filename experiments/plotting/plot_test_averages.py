import os
import numpy as np
import matplotlib.pyplot as plt

from plot_util import (
    SUPERVISED, SEMISUPERVISED, F1_SCORES
)

# --- Style copied from your guidance script ---
plt.rcParams.update({
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
})


def _dedupe_preserve_order(seq):
    seen = set()
    out = []
    for x in seq:
        if x in seen:
            continue
        seen.add(x)
        out.append(x)
    return out


def plot_single_dataset_f1(
    f1_scores,
    supervised_methods,
    semisupervised_methods,
    title="Test set performance",
    ylabel="F1 score (test)",
    highlight_method="MicroMatch (microSAM-em)",  # optional
    display_name_map=None,
    save_path="f1_single_dataset.png",
):
    supervised_methods = _dedupe_preserve_order(supervised_methods)
    semisupervised_methods = _dedupe_preserve_order(semisupervised_methods)
    methods = supervised_methods + semisupervised_methods

    # Keep only methods that actually have a score
    methods = [m for m in methods if m in f1_scores and f1_scores[m] is not None]
    vals = np.asarray([float(f1_scores[m]) for m in methods], dtype=float)
    x = np.arange(len(methods))

    if display_name_map is None:
        display_name_map = {m: m for m in methods}

    color_top1 = "#1f77b4"
    color_top2 = "#6baed6"
    color_top3 = "#c6dbef"
    color_rest = "#d9d9d9"

    colors = [color_rest] * len(methods)
    sorted_idx = np.argsort(vals)[::-1]
    top_idx = sorted_idx[:3]
    if len(top_idx) > 0:
        colors[top_idx[0]] = color_top1
    if len(top_idx) > 1:
        colors[top_idx[1]] = color_top2
    if len(top_idx) > 2:
        colors[top_idx[2]] = color_top3

    fig, ax = plt.subplots(figsize=(10, 3.6))

    ax.bar(x, vals, color=colors)

    highlight_indices = [i for i, m in enumerate(methods) if m == highlight_method]

    # value annotations (matching your style; no ranks since this is a single dataset)
    for i, v in enumerate(vals):
        y_text = min(v + 0.01, 0.98)
        fontweight = "bold" if i in highlight_indices else "normal"
        ax.text(
            x[i], y_text, f"{v:.3f}",
            ha="center", va="bottom",
            fontsize=8, fontweight=fontweight
        )

    disp_names = [display_name_map.get(m, m) for m in methods]
    ax.set_xticks(x)
    ax.set_xticklabels(disp_names, rotation=45, ha="right")

    xticklabels = ax.get_xticklabels()
    for idx_lbl, lbl in enumerate(xticklabels):
        if idx_lbl in highlight_indices:
            lbl.set_fontweight("bold")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.set_title(title, fontweight="bold")
    ax.set_ylabel(ylabel, fontweight="bold")
    ax.set_ylim(0.0, 1.0)

    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, bbox_inches="tight", dpi=300)
        root, _ = os.path.splitext(save_path)
        fig.savefig(root + ".svg", bbox_inches="tight")

    return fig, ax


if __name__ == "__main__":
    plot_single_dataset_f1(
        f1_scores=F1_SCORES,
        supervised_methods=SUPERVISED,
        semisupervised_methods=SEMISUPERVISED,
        title="Benchmark models (F1 on test set)",
        highlight_method="MicroMatch (microSAM-em)",
        save_path="f1_benchmark_single_dataset.png",
    )
