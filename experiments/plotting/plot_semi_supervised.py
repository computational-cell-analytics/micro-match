import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from plot_util import FONT_SIZES, colormap_top3

FONTSIZE_EXTRA = 4
# The figure is included with width=0.76\linewidth in the paper. Shrinking the figure by the same
# factor keeps the printed text size equal to the other plots.
LATEX_WIDTH_SCALE = 0.76

# Model names as set by `model_name` in the model_benchmarking configs.
BACKBONES = {
    "unet-from-scratch": "UNet",
    "sam": "SAM",
    "microsam-lm": r"$\mu$SAM-lm",
    "microsam-em": r"$\mu$SAM-em",
    "sam2": "SAM2",
    "microsam2": r"$\mu$SAM2",
    "dinov3": "DINOv3",
}
METHODS = {
    "mean-teacher": ("Mean Teacher", "///"),
    "fix-match": ("FixMatch", "\\\\\\"),
    "uni-matchv2": ("UniMatch v2", "xxx"),
}

TITLES = {
    "seymour": "Seymour: Nucleus Segmentation",
    "mito_em": "MitoEM: Mitochondrion Segmentation",
    "cremi": "CREMI: Neurite Segmentation",
}


def model_name(method, backbone):
    """Return the config `model_name` for a method/backbone pair; the UNet SSL runs have no suffix."""
    if method is None:
        return backbone
    if backbone == "unet-from-scratch":
        return method
    return f"{method}-{backbone}"


def methods_for(backbone):
    """Return the training methods of a backbone (None = supervised); UniMatch v2 was not trained for the UNet."""
    methods = [None, *METHODS]
    if backbone == "unet-from-scratch":
        methods.remove("uni-matchv2")
    return methods


def load_metrics(input_dir, metric):
    """Load the 'all-averaged' metric of every benchmarking model; missing results become NaN."""
    metric_dict = {}
    for backbone in BACKBONES:
        for method in methods_for(backbone):
            name = model_name(method, backbone)
            path = os.path.join(input_dir, f"{name}_test_results.csv")
            if not os.path.exists(path):
                print(f"Missing results for {name}")
                metric_dict[name] = np.nan
                continue
            df = pd.read_csv(path)
            metric_dict[name] = df[df["dataset"] == "all-averaged"][metric].values[0]
    return metric_dict


def _barplot_one_panel(ax, metric_dict, dataset_name, metric):
    """Plot one bar group per backbone: supervised bar followed by one bar per semi-supervised method.

    Semi-supervised bars are coloured by their top-3 rank. For MitoEM, models with the
    muSAM-em backbone are greyed out and excluded from the ranking, since it was trained on MitoEM.
    """
    bar_width = 0.22
    entries = []  # (x, name, method)
    for gi, backbone in enumerate(BACKBONES):
        group_methods = methods_for(backbone)
        offsets = (np.arange(len(group_methods)) - (len(group_methods) - 1) / 2) * bar_width
        for offset, method in zip(offsets, group_methods):
            entries.append((gi + offset, model_name(method, backbone), method))

    xs = np.array([e[0] for e in entries])
    names = [e[1] for e in entries]
    values = np.array([metric_dict[n] for n in names], dtype=float)
    is_semi = np.array([e[2] is not None for e in entries])
    is_greyed = np.array([dataset_name == "mito_em" and "microsam-em" in n for n in names])

    worst = np.inf if metric.lower() == "cremi_score" else -np.inf
    ranking_values = np.where(is_semi & ~is_greyed & ~np.isnan(values), values, worst)
    rank_colors = colormap_top3(ranking_values, descending=metric.lower() != "cremi_score")

    for x, name, method, value, rank_color, greyed in zip(xs, names, [e[2] for e in entries],
                                                            values, rank_colors, is_greyed):
        if np.isnan(value):
            continue
        ax.bar(
            x, value, width=bar_width,
            color=rank_color if method is not None else "#d9d9d9",
            alpha=0.3 if greyed else 0.8,
            edgecolor="black", linewidth=0.5,
            hatch=METHODS[method][1] if method is not None else "",
        )
        # The rotated text box is centred above its bar, so it does not reach the neighbouring bars.
        ax.text(x, value + 0.01, f"{value:.3f}", ha="center", va="bottom",
                rotation=60, fontsize=FONT_SIZES["value"] - 1, fontweight="bold", color="grey" if greyed else "black")

    ax.set_title(TITLES.get(dataset_name, dataset_name), fontsize=FONT_SIZES["title"] + FONTSIZE_EXTRA,
                 fontweight="bold", y=0.9, pad=0)

    if metric.lower() == "cremi_score":
        ax.set_ylabel("Cremi Score", fontsize=FONT_SIZES["ylabel"] + FONTSIZE_EXTRA)
        ax.set_ylim(0, 1.6)
    elif metric.lower() == "msa":
        ax.set_ylabel("mSA", fontsize=FONT_SIZES["ylabel"] + FONTSIZE_EXTRA)
        ax.set_ylim(0, 0.9)
    else:
        ax.set_ylabel(metric, fontsize=FONT_SIZES["ylabel"] + FONTSIZE_EXTRA)

    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.set_xticks(np.arange(len(BACKBONES)))
    ax.set_xticklabels(BACKBONES.values(), fontsize=FONT_SIZES["ticks"] + 2)
    if dataset_name == "mito_em":
        ax.get_xticklabels()[list(BACKBONES).index("microsam-em")].set_color("grey")
    ax.tick_params(axis="y", labelsize=FONT_SIZES["ticks"])


def plot_testset_averages(metrics_dicts, datasets, metrics, save_path=None):
    fig, axes = plt.subplots(nrows=3, ncols=1, figsize=(12 * LATEX_WIDTH_SCALE, 17.4 * LATEX_WIDTH_SCALE))

    for ax, metric_dict, dataset, metric in zip(axes, metrics_dicts, datasets, metrics):
        _barplot_one_panel(ax, metric_dict, dataset_name=dataset, metric=metric)

    legend_elements = [Patch(facecolor="#d9d9d9", edgecolor="black", label="Supervised")] + [
        Patch(facecolor="#d9d9d9", edgecolor="black", hatch=hatch, label=label)
        for label, hatch in METHODS.values()
    ]
    # Anchor the legend to the top axes, so it is centred over the plot box and not over the whole figure.
    axes[0].legend(handles=legend_elements, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=len(legend_elements),
                   fontsize=FONT_SIZES["legend"] + 2)
    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, bbox_inches="tight", dpi=300)
    plt.show()

    return fig, axes


if __name__ == "__main__":

    datasets = ["seymour", "mito_em", "cremi"]
    metrics = ["msa", "msa", "cremi_score"]

    metric_dicts = []
    for dataset, metric in zip(datasets, metrics):
        print(f"Loading {metric} for {dataset}...")
        input_dir = f"/Users/marei/git-repositories/micro-match/experiments/{dataset}/model_benchmarking/evaluation"
        metric_dicts.append(load_metrics(input_dir, metric=metric))

    plot_testset_averages(
        metric_dicts,
        datasets,
        metrics,
        save_path="plots/semi_supervised_results.pdf",
    )
