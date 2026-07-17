import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from plot_util import (
    SUPERVISED,
    SEMISUPERVISED,
    NAME_MAP,
    FONT_SIZES,
    load_metric_from_folder,
    colormap_top1,
)

MODELS = {
    "unet": "UNet",
    "unetr-microsam-lm": r"$\mu$SAM-lm",
    "unetr-microsam-em": r"$\mu$SAM-em",
    "mean-teacher-unetr": r"MT ($\mu$SAM-em)",
}

def _barplot_one_panel(
    ax,
    metric_dict,
    dataset_name,
    metric,
):

    ordered_keys = [k for k in MODELS]
    values = [metric_dict[k] for k in ordered_keys]
    values = np.array(values, dtype=float)
    labels = [MODELS.get(k, k) for k in ordered_keys]

    colors = colormap_top1(values)

    bars = ax.bar([k for k in ordered_keys], values, color=colors, alpha=0.8, edgecolor='black', linewidth=0.5)

    # Add value labels on top of each bar
    for i, bar in enumerate(bars):
        height = bar.get_height()
        if height > 0:  # only label bars with positive height
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01, f'{height:.3f}', 
                    ha='center', va='bottom', fontsize=FONT_SIZES["value"], fontweight='bold')
        if ordered_keys[i] == "mean-teacher-unetr":
            bar.set_hatch('///')

    if dataset_name == "golgi":
        title = f"Endoplasmic Reticulum"
    elif dataset_name == "ves":
        title = f"Vesicles"
    elif dataset_name == "endo":
        title = f"Endosomes"
    else:
        title = dataset_name

    # Customize the chart
    ax.set_title(title, fontsize=FONT_SIZES["title"], fontweight='bold', y=0.9, pad=0, loc='left', x=0.05)

    if dataset_name == "golgi":
        ax.set_ylabel('Dice', fontsize=FONT_SIZES["ylabel"])
    # else:
    #     ax.set_ylabel('', fontsize=FONT_SIZES["ylabel"])
    ax.set_ylim(0, 1.0)

    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.set_xticks(np.arange(len(values)))
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=FONT_SIZES["ticks"])

    if dataset_name == "ves":
        legend_elements = [
            Patch(facecolor="#d9d9d9", edgecolor='black', hatch='',      label='Supervised'),
            Patch(facecolor="#d9d9d9", edgecolor='black', hatch='///',   label='Semi‑supervised')
        ]
        ax.legend(handles=legend_elements, loc='upper right', fontsize=FONT_SIZES["legend"])


def plot_data_scaling(
    metrics_dicts,
    datasets,
    metrics,
    save_path=None,
):

    fig, axes = plt.subplots(
        nrows=1, ncols=3,
        figsize=(12, 4),
    )

    for idx, (metric_dict, dataset, metric) in enumerate(zip(metrics_dicts, datasets, metrics)):
        ax_sup = axes[idx]
        _barplot_one_panel(
            ax_sup, 
            metric_dict,
            dataset_name=dataset,
            metric=metric,
        )

    fig.tight_layout()
    plt.show()

    if save_path is not None:
        fig.savefig(save_path, bbox_inches="tight", dpi=300)

    return fig, axes


# ---------------- Example usage ----------------
if __name__ == "__main__":

    datasets = ["golgi", "endo", "ves"]
    metric = "dice_fg"

    metric_dicts = []

    for i, dataset in enumerate(datasets):
        print(f"Loading {metric} for {dataset}...")
        input_dir = f"/Users/marei/git-repositories/micro-match/experiments/cellmaps/{dataset}"
        metric_dict = load_metric_from_folder(input_dir, metric=metric)
        metric_dicts.append(metric_dict)

    # print(metric_dicts)

    plot_data_scaling(
        metric_dicts,
        datasets,
        metric,
        save_path="cellmaps_results.pdf",
    )
