import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from plot_util import FONT_SIZES, load_metric_from_folder, colormap_top1
from plot_semi_supervised import BACKBONES, METHODS

EXPERIMENT_DIR = "/Users/marei/git-repositories/micro-match/experiments"
DATASET_NAMES = {"seymour": "Seymour", "mito_em": "MitoEM", "cremi": "CREMI"}


def add_benchmark_result(metric_dict, dataset, metric):
    """Add the model_benchmarking result of the data scaling model as the first (1 block) entry.

    The benchmarking model name is the data scaling name without the '-<n>blocks' suffix.
    """
    name = re.sub(r"-\dblocks$", "", next(iter(metric_dict)))
    path = f"{EXPERIMENT_DIR}/{dataset}/model_benchmarking/evaluation/{name}_test_results.csv"
    df = pd.read_csv(path)
    metric_dict[name] = df[df["dataset"] == "all-averaged"][metric].values[0]
    return metric_dict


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

    model = ordered_keys[0]
    method = next(m for m in METHODS if model.startswith(m))
    backbone = model.removeprefix(f"{method}-")
    title = f"{DATASET_NAMES.get(dataset_name, dataset_name)}:\n{METHODS[method][0]} ({BACKBONES[backbone]})"

    # Customize the chart
    ax.set_title(title, fontsize=FONT_SIZES["title"], fontweight='bold', y=0.85, pad=0)

    if dataset_name == "cremi" and metric.lower() == "cremi_score":
        ax.set_ylabel('Cremi Score', fontsize=FONT_SIZES["ylabel"])
        ax.set_ylim(0, 1.0)
        
    elif metric.lower() == "msa":
        ax.set_ylabel('mSA', fontsize=FONT_SIZES["ylabel"])
        ax.set_ylim(0, 0.8)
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
    fig.text(0.5, 0, 'Number of train data blocks', ha='center', fontsize=FONT_SIZES["xlabel"])

    fig.tight_layout()
    plt.show()

    if save_path is not None:
        fig.savefig(save_path, bbox_inches="tight", dpi=300)
        # root, _ = os.path.splitext(save_path)
        # fig.savefig(root + ".svg", bbox_inches="tight")

    return fig, axes


# ---------------- Example usage ----------------
if __name__ == "__main__":

    datasets = ["seymour", "mito_em", "cremi"]
    metrics = ["msa", "msa", "cremi_score"]

    metric_dicts = []

    for i, (dataset, metric) in enumerate(zip(datasets, metrics)):
        print(f"Loading {metric} for {dataset}...")
        input_dir = f"{EXPERIMENT_DIR}/{dataset}/data_scaling/evaluation"
        metric_dict = load_metric_from_folder(input_dir, metric=metric)
        metric_dict = add_benchmark_result(metric_dict, dataset, metric)
        metric_dicts.append(metric_dict)

    plot_data_scaling(
        metric_dicts,
        datasets,
        metrics,
        save_path="plots/data_scaling_results.pdf",
    )
