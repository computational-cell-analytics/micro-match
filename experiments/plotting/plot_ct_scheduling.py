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
    "meanteacher-1": "MT",
    "fixmatch-1": "FM",
    "micromatch-1": "UM",
    "meanteacher-2": "MT",
    "fixmatch-2": "FM",
    "micromatch-2": "UM",
    "meanteacher-3": "MT",
    "fixmatch-3": "FM",
    "micromatch-3": "UM",
    "meanteacher-4": "MT",
    "fixmatch-4": "FM",
    "micromatch-4": "UM",
    "meanteacher-5": "MT",
    "fixmatch-5": "FM",
    "micromatch-5": "UM",
    "meanteacher-6": "MT",
    "fixmatch-6": "FM",
    "micromatch-6": "UM",
}

FONTSIZE_EXTRA = 4


def _barplot_one_panel(
    ax,
    metric_dict,
    dataset_name,
    metric,
    show_legend=False,
):

    ordered_keys = [k for k in MODELS if k in metric_dict]
    values = [metric_dict[k] for k in ordered_keys]
    values = np.array(values, dtype=float)

    labels = [MODELS.get(k, k) for k in ordered_keys]
    # Extract split number (1–6)
    indices = np.array([int(k.split("-")[-1]) for k in ordered_keys])

    # Create 6 distinct colors from a colormap
    cmap = cmap = plt.get_cmap("Pastel2")  # or "Pastel2"   # good categorical colormap
    colors = [cmap(i - 1) for i in indices]  # i-1 because indices are 1..6
    
    # Define labels for the legend
    legend_labels =  [r"1: $t_c$ = 0.5", r"2: $t_c$ = 0.7", r"3: $t_c$ = 0.9", r"4: decrease $t_c$", r"5: increase $t_c$ (1/2 training)", r"6: increase $t_c$ (full training)"]

    bars = ax.bar(np.arange(len(values)), values, color=colors, alpha=0.8, edgecolor='black', linewidth=0.5)

    # Add value labels on top of each bar
    for i, bar in enumerate(bars):
        height = bar.get_height()
        if height > 0:  # only label bars with positive height
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01, f'{height:.3f}', 
                    ha='center', va='bottom', fontsize=FONT_SIZES["value"])

    if dataset_name == "mito_em":
        title = f"MitoEM:\nMitochondrion Segmentation"
    elif dataset_name == "cremi":
        title = f"CREMI:\nNeurite Segmentation"
    else:
        title = dataset_name

    # Customize the chart
    ax.set_title(title, fontsize=FONT_SIZES["title"]+FONTSIZE_EXTRA, fontweight='bold', x=0.05, y=0.9, pad=0, loc='left')

    if dataset_name == "cremi" and metric.lower() == "cremi_score":
        ax.set_ylabel('Average Cremi Score per method', fontsize=FONT_SIZES["ylabel"]+FONTSIZE_EXTRA)
        ax.set_ylim(0, 1.0)
    elif metric.lower() == "msa":
        ax.set_ylabel('Average mSA per method', fontsize=FONT_SIZES["ylabel"]+FONTSIZE_EXTRA)
        ax.set_ylim(0, 0.8)
    else:
        ax.set_ylabel(metric, fontsize=FONT_SIZES["ylabel"]+FONTSIZE_EXTRA)

    ax.grid(axis='y', alpha=0.3, linestyle='--')
    
    # Rotate x-axis labels by 45 degrees
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=FONT_SIZES["ticks"]+FONTSIZE_EXTRA)

    if show_legend:
        legend_patches = [Patch(facecolor=cmap(i), edgecolor='black', linewidth=0.5, label=legend_labels[i]) 
                            for i in range(6)]
        ax.legend(handles=legend_patches, loc='upper right', fontsize=FONT_SIZES["xlabel"])


def plot_ct_scheduling(
    metrics_dicts,
    datasets,
    metrics,
    save_path=None,
):

    fig, axes = plt.subplots(
        nrows=1, ncols=2,
        figsize=(15, 7),
    )

    for idx, (metric_dict, dataset, metric) in enumerate(zip(metrics_dicts, datasets, metrics)):
        ax_sup = axes[idx]
        _barplot_one_panel(
            ax_sup, 
            metric_dict,
            dataset_name=dataset,
            metric=metric,
            show_legend=(idx == 1),
        )
    
    fig.tight_layout()
    plt.show()

    if save_path is not None:
        fig.savefig(save_path, bbox_inches="tight", dpi=300)
        # root, _ = os.path.splitext(save_path)
        # fig.savefig(root + ".svg", bbox_inches="tight")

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
        save_path="plots/ct_scheduling_results.pdf",
    )