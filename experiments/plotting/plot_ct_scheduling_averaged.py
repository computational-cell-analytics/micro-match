import os
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from plot_util import FONT_SIZES, load_metric_from_folder, colormap_top1

N_SCHEDULES = 6


def _barplot_one_panel(
    ax,
    metric_dict,
    dataset_name,
    metric,
):

    # Keys look like '<method>-<backbone>-<schedule>-rep<r>'; average over all methods, backbones and repeats.
    runs = defaultdict(list)
    for key, value in metric_dict.items():
        runs[int(key.rsplit("-", 3)[2])].append(value)

    for s in range(1, N_SCHEDULES + 1):
        print(f"  {dataset_name} schedule {s}: {np.mean(runs[s]) if runs[s] else np.nan:.3f} over {len(runs[s])} runs")
    values = np.array([np.mean(runs[s]) if runs[s] else np.nan for s in range(1, N_SCHEDULES + 1)])
    stds = np.array([np.std(runs[s]) if runs[s] else np.nan for s in range(1, N_SCHEDULES + 1)])
    labels = [r"$t_c$ = 0.5", r"$t_c$ = 0.7", r"$t_c$ = 0.9", r"decrease $t_c$", r"increase $t_c$ (1/2 training)", r"increase $t_c$ (full training)"]

    if metric.lower() == "cremi_score":
        colors = colormap_top1(values, descending=False)
    else:
        colors = colormap_top1(values)

    bars = ax.bar(np.arange(len(values)), values, yerr=stds, capsize=3, color=colors, alpha=0.8, edgecolor='black', linewidth=0.5)

    # Add value labels on top of each bar
    for bar, std in zip(bars, stds):
        height = bar.get_height()
        if height > 0:  # only label bars with positive height
            ax.text(bar.get_x() + bar.get_width()/2., height + std + 0.01, f'{height:.3f}',
                    ha='center', va='bottom', fontsize=FONT_SIZES["value"], fontweight='bold')

    if dataset_name == "mito_em":
        title = f"MitoEM:\nMitochondrion Segmentation"
    elif dataset_name == "cremi":
        title = f"CREMI:\nNeurite Segmentation"
    else:
        title = dataset_name

    # Customize the chart
    ax.set_title(title, fontsize=FONT_SIZES["title"], fontweight='bold', y=0.85, pad=0)

    if dataset_name == "cremi" and metric.lower() == "cremi_score":
        ax.set_ylabel('Average Cremi Score', fontsize=FONT_SIZES["ylabel"])
        ax.set_ylim(0, 1.35)
    elif metric.lower() == "msa":
        ax.set_ylabel('Average mSA', fontsize=FONT_SIZES["ylabel"])
        ax.set_ylim(0, 0.75)
    else:
        ax.set_ylabel(metric, fontsize=FONT_SIZES["ylabel"])

    ax.grid(axis='y', alpha=0.3, linestyle='--')
    
    # Rotate x-axis labels by 45 degrees
    ax.set_xlim(-0.5, N_SCHEDULES - 0.5)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=FONT_SIZES["ticks"])


def plot_ct_scheduling(
    metrics_dicts,
    datasets,
    metrics,
    save_path=None,
):

    fig, axes = plt.subplots(
        nrows=1, ncols=2,
        figsize=(10, 5),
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
        root, _ = os.path.splitext(save_path)
        fig.savefig(root + "_average.pdf", bbox_inches="tight", dpi=300)
        # fig.savefig(root + "_average.svg", bbox_inches="tight")

    return fig, axes


# ---------------- Example usage ----------------
if __name__ == "__main__":

    datasets = ["mito_em", "cremi"]
    metrics = ["msa", "cremi_score"]

    metric_dicts = []

    for i, (dataset, metric) in enumerate(zip(datasets, metrics)):
        print(f"Loading {metric} for {dataset}...")
        input_dir = f"/Users/marei/git-repositories/micro-match/experiments/{dataset}/ct_scheduling/repeats/evaluation"
        metric_dict = load_metric_from_folder(input_dir, metric=metric)
        metric_dicts.append(metric_dict)

    plot_ct_scheduling(
        metric_dicts,
        datasets,
        metrics,
        save_path="plots/ct_scheduling_results.pdf",
    )
