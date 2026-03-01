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

def _barplot_one_panel(
    ax,
    metric_dict,
    dataset_name,
    metric,
):

    ordered_keys = sorted(
    (k for k in metric_dict.keys()),
    key=lambda k: (_suffix_order := {"2blocks":1, "3blocks":2, "4blocks":3}).get(
        next((s for s in _suffix_order if s in k), ""), 0)
    )

    values = [metric_dict[k] for k in ordered_keys]
    values = np.array(values, dtype=float)

    if metric.lower() == "cremi_score":
        colors = colormap_top1(values, descending=False)
    else:
        colors = colormap_top1(values)

    bars = ax.bar([k for k in ordered_keys], values, color=colors, alpha=0.8, edgecolor='black', linewidth=0.5)

    # Add value labels on top of each bar
    for i, bar in enumerate(bars):
        height = bar.get_height()
        if height > 0:  # only label bars with positive height
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01, f'{height:.3f}', 
                    ha='center', va='bottom', fontsize=FONT_SIZES["value"], fontweight='bold')

    if dataset_name == "seymour":
        model = r"UniMatch V2 ($\mu$SAM-em)"
        title = f"Fruit Fly Larva Brain (Nucleus Segmentation):\n{model}"
    elif dataset_name == "mito_em":
        title = f"MitoEM (Mitochondria Segmentation):\nMeanTeacher (SAM)"
    elif dataset_name == "cremi":
        title = f"CREMI (Neuron Segmentation):\nMeanTeacher (SAM)"
    else:
        title = dataset_name

    # Customize the chart
    ax.set_title(title, fontsize=FONT_SIZES["title"], fontweight='bold', pad=20)
    ax.set_xlabel('Number of train data blocks', fontsize=FONT_SIZES["xlabel"])

    if dataset_name == "cremi" and metric.lower() == "cremi_score":
        ax.set_ylabel('Cremi Score', fontsize=FONT_SIZES["ylabel"])
        ax.set_ylim(0, 1.4)
    elif metric.lower() == "msa":
        ax.set_ylabel('mSA', fontsize=FONT_SIZES["ylabel"])
        ax.set_ylim(0, 1.0)
    else:
        ax.set_ylabel(metric, fontsize=FONT_SIZES["ylabel"])

    ax.grid(axis='y', alpha=0.3, linestyle='--')
    
    # Rotate x-axis labels by 45 degrees
    if dataset_name == "seymour":
        labels = np.arange(1, 5, 1)
        ax.set_xticks(np.arange(len(ordered_keys)))
        ax.set_xticklabels(labels, fontsize=FONT_SIZES["ticks"])
    elif dataset_name == "mito_em":
        labels = np.arange(2, 9, 2)
        ax.set_xticks(np.arange(len(ordered_keys)))
        ax.set_xticklabels(labels, fontsize=FONT_SIZES["ticks"])
    elif dataset_name == "cremi":
        labels = np.arange(3, 13, 3)
        ax.set_xticks(np.arange(len(ordered_keys)))
        ax.set_xticklabels(labels, fontsize=FONT_SIZES["ticks"])
    # ax.set_xticks(np.arange(len(values)))
    # ax.set_xticklabels(np.arange(1, len(values)+1), fontsize=FONT_SIZES["ticks"])


def plot_data_scaling(
    metrics_dicts,
    datasets,
    metrics,
    save_path=None,
):

    fig, axes = plt.subplots(
        nrows=3, ncols=1,
        figsize=(8, 12),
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
        root, _ = os.path.splitext(save_path)
        fig.savefig(root + ".svg", bbox_inches="tight")

    return fig, axes


# ---------------- Example usage ----------------
if __name__ == "__main__":

    datasets = ["seymour", "mito_em", "cremi"]
    metrics = ["msa", "msa", "cremi_score"]

    metric_dicts = []

    for i, (dataset, metric) in enumerate(zip(datasets, metrics)):
        print(f"Loading {metric} for {dataset}...")
        input_dir = f"/Users/marei/git-repositories/micro-match/experiments/{dataset}/data_scaling/evaluation"
        metric_dict = load_metric_from_folder(input_dir, metric=metric)
        metric_dicts.append(metric_dict)

    plot_data_scaling(
        metric_dicts,
        datasets,
        metrics,
        save_path="data_scaling_results.pdf",
    )
