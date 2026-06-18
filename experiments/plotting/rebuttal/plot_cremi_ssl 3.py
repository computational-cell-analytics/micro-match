import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from plot_util import (
    SUPERVISED,
    SEMISUPERVISED,
    BACKBONES,
    NAME_MAP,
    FONT_SIZES,
    load_metric_from_folder,
    colormap_top3,
)


FONT_SIZES = {
    "title"      : 24,   # plot title
    "xlabel"     : 24,   # x‑axis label
    "ylabel"     : 20,   # y‑axis label
    "ticks"      : 18,   # x‑ and y‑tick labels
    "value"      : 10,   # numbers printed on top of the bars
    "legend"     : 18,   # legend text
}


def _barplot_cremi(ax, metric_dict, metric):

    ordered_keys = [k for k in SEMISUPERVISED if k in metric_dict]
    values = np.array([metric_dict[k] for k in ordered_keys], dtype=float)
    labels = [NAME_MAP.get(k, k) for k in ordered_keys]

    backbones = BACKBONES
    values_backbones = [metric_dict[k] for k in backbones]

    x = np.arange(len(labels))
    bar_width = 0.425

    if metric.lower() == "cremi_score":
        colors = colormap_top3(values, descending=False)
    else:
        colors = colormap_top3(values)

    bars_sup = ax.bar(
        x - bar_width / 2, values_backbones, width=bar_width,
        color="#d9d9d9", alpha=0.8, edgecolor='black', linewidth=0.5, label='Supervised',
    )
    bars_semi = ax.bar(
        x + bar_width / 2, values, width=bar_width,
        color=colors, alpha=0.8, edgecolor='black', linewidth=0.5, hatch='///', label='Semi-supervised',
    )

    for bar in (*bars_sup, *bars_semi):
        height = bar.get_height()
        if height > 0:
            ax.text(
                bar.get_x() + bar.get_width() / 2., height + 0.01, f'{height:.2f}',
                ha='center', va='bottom', fontsize=FONT_SIZES["value"], fontweight='bold',
            )

    ax.set_title("CREMI", fontsize=FONT_SIZES["title"], fontweight='bold', y=0.9, pad=0)

    if metric.lower() == "cremi_score":
        ax.set_ylabel('CREMI Score', fontsize=FONT_SIZES["ylabel"])
        ax.set_ylim(0, 1.4)
    else:
        ax.set_ylabel(metric, fontsize=FONT_SIZES["ylabel"])

    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=FONT_SIZES["ticks"])
    ax.tick_params(axis='y', labelsize=FONT_SIZES["ticks"])

    legend_elements = [
        Patch(facecolor="#d9d9d9", edgecolor='black', hatch='',    label='Supervised'),
        Patch(facecolor="#d9d9d9", edgecolor='black', hatch='///', label='Semi-supervised'),
    ]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=FONT_SIZES["legend"])


def plot_cremi(metric_dict, metric, save_path=None):

    fig, ax = plt.subplots(figsize=(10, 5))
    _barplot_cremi(ax, metric_dict, metric)
    fig.tight_layout()
    plt.show()

    if save_path is not None:
        fig.savefig(save_path, bbox_inches="tight", dpi=300)
        root, _ = os.path.splitext(save_path)
        fig.savefig(root + ".svg", bbox_inches="tight")

    return fig, ax


# ---------------- Example usage ----------------
if __name__ == "__main__":

    metric = "cremi_score"
    input_dir = "/Users/marei/git-repositories/micro-match/experiments/cremi/model_benchmarking/evaluation"
    print(f"Loading {metric} for cremi...")
    metric_dict = load_metric_from_folder(input_dir, metric=metric)

    plot_cremi(metric_dict, metric, save_path="cremi_ssl_results.pdf")
