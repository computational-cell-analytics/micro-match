import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from plot_util import (
    SUPERVISED,
    SEMISUPERVISED,
    NAME_MAP,
    FONT_SIZES,
    colormap_top3,
    load_metric_from_folder,
    colormap_top1,
)

MODELS = {
    "meanteacher-1": "MT (1)",
    "fixmatch-1": "FM (1)",
    "micromatch-1": "UM (1)",
    "meanteacher-2": "MT (2)",
    "fixmatch-2": "FM (2)",
    "micromatch-2": "UM (2)",
    "meanteacher-3": "MT (3)",
    "fixmatch-3": "FM (3)",
    "micromatch-3": "UM (3)",
    "meanteacher-4": "MT (4)",
    "fixmatch-4": "FM (4)",
    "micromatch-4": "UM (4)",
    "meanteacher-5": "MT (5)",
    "fixmatch-5": "FM (5)",
    "micromatch-5": "UM (5)",
    "meanteacher-6": "MT (6)",
    "fixmatch-6": "FM (6)",
    "micromatch-6": "UM (6)",
}


def _barplot_one_panel(
    ax,
    metric_dict,
    dataset_name,
    metric,
    average,
):

    ordered_keys = [k for k in MODELS if k in metric_dict]
    values = [metric_dict[k] for k in ordered_keys]
    values = np.array(values, dtype=float)

    if average:
        # Extract the split index (1–6) from each model name
        indices = np.array([int(k.split("-")[-1]) for k in ordered_keys])

        # Compute average per split (1–6)
        values = np.array([
            values[indices == i].mean() if np.any(indices == i) else np.nan
            for i in range(1, 7)
        ])
        labels = ["CT 0.5", "CT 0.7", "CT 0.9", "CT decrease over training", "CT increase over 1/2 training", "CT increase over training"]

        if metric.lower() == "cremi_score":
            colors = colormap_top1(values, descending=False)
        else:
            colors = colormap_top1(values)
    else:
        labels = [MODELS.get(k, k) for k in ordered_keys]
        # Extract split number (1–6)
        indices = np.array([int(k.split("-")[-1]) for k in ordered_keys])

        # Create 6 distinct colors from a colormap
        cmap = cmap = plt.get_cmap("Pastel2")  # or "Pastel2"   # good categorical colormap
        colors = [cmap(i - 1) for i in indices]  # i-1 because indices are 1..6
        
        # Define labels for the legend
        legend_labels = ["1: CT 0.5", "2: CT 0.7", "3: CT 0.9", "4: CT decrease over training", "5: CT increase over 1/2 training", "6: CT increase over training"]

    bars = ax.bar(np.arange(len(values)), values, color=colors, alpha=0.8, edgecolor='black', linewidth=0.5)

    # Add value labels on top of each bar
    for i, bar in enumerate(bars):
        height = bar.get_height()
        if height > 0:  # only label bars with positive height
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01, f'{height:.3f}', 
                    ha='center', va='bottom', fontsize=FONT_SIZES["value"], fontweight='bold')

    if dataset_name == "mito_em":
        title = f"MitoEM:\nMitochondrion Segmentation"
    elif dataset_name == "cremi":
        title = f"CREMI:\nNeurite Segmentation"
    else:
        title = dataset_name

    # Customize the chart
    if average:
        ax.set_title(title, fontsize=FONT_SIZES["title"], fontweight='bold', y=0.9, pad=0)
    else:
        ax.set_title(title, fontsize=FONT_SIZES["title"], fontweight='bold', x=0.05, y=0.9, pad=0, loc='left')

    if dataset_name == "cremi" and metric.lower() == "cremi_score":
        ax.set_ylabel('Average Cremi Score per method', fontsize=FONT_SIZES["ylabel"])
        ax.set_ylim(0, 2)
    elif metric.lower() == "msa":
        ax.set_ylabel('Average mSA per method', fontsize=FONT_SIZES["ylabel"])
        ax.set_ylim(0, 1.0)
    else:
        ax.set_ylabel(metric, fontsize=FONT_SIZES["ylabel"])

    ax.grid(axis='y', alpha=0.3, linestyle='--')
    
    # Rotate x-axis labels by 45 degrees
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=FONT_SIZES["ticks"])

    if not average:
        legend_patches = [Patch(facecolor=cmap(i), edgecolor='black', linewidth=0.5, label=legend_labels[i]) 
                         for i in range(6)]
        ax.legend(handles=legend_patches, loc='upper right', fontsize=FONT_SIZES["xlabel"])


def plot_ct_scheduling(
    metrics_dicts,
    datasets,
    metrics,
    average=True,
    save_path=None,
):

    fig, axes = plt.subplots(
        nrows=2, ncols=1,
        figsize=(10, 12),
    )

    for idx, (metric_dict, dataset, metric) in enumerate(zip(metrics_dicts, datasets, metrics)):
        ax_sup = axes[idx]
        _barplot_one_panel(
            ax_sup, 
            metric_dict,
            dataset_name=dataset,
            metric=metric,
            average=average,
        )
    
    fig.tight_layout()
    plt.show()

    if save_path is not None:
        if average:
            root, _ = os.path.splitext(save_path)
            fig.savefig(root + "_average.pdf", bbox_inches="tight", dpi=300)
            fig.savefig(root + "_average.svg", bbox_inches="tight")
        else:
            fig.savefig(save_path, bbox_inches="tight", dpi=300)
            root, _ = os.path.splitext(save_path)
            fig.savefig(root + ".svg", bbox_inches="tight")

    return fig, axes


# ---------------- Example usage ----------------
if __name__ == "__main__":

    datasets = ["mito_em", "cremi"]
    metrics = ["msa", "cremi_score"]

    metric_dicts = []

    for i, (dataset, metric) in enumerate(zip(datasets, metrics)):
        print(f"Loading {metric} for {dataset}...")
        input_dir = f"/Users/marei/git-repositories/micro-match/experiments/{dataset}/ct_scheduling/evaluation"
        metric_dict = load_metric_from_folder(input_dir, metric=metric)
        metric_dicts.append(metric_dict)

    plot_ct_scheduling(
        metric_dicts,
        datasets,
        metrics,
        average=False,
        save_path="ct_scheduling_results.pdf",
    )
