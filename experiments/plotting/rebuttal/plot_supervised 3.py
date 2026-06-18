import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from plot_util import (
    SUPERVISED,
    SEMISUPERVISED,
    NAME_MAP,
    load_metric_from_folder,
    colormap_top3,
)

FONT_SIZES = {
    "title"      : 18,   # plot title
    "xlabel"     : 18,   # x‑axis label
    "ylabel"     : 18,   # y‑axis label
    "ticks"      : 18,   # x‑ and y‑tick labels
    "value"      : 9,   # numbers printed on top of the bars
}


def _barplot_one_panel(
    ax,
    metric_dict,
    dataset_name,
    metric,
):

    ordered_keys = [k for k in SUPERVISED]
    values = [metric_dict[k] if k in metric_dict else 0.0 for k in ordered_keys]
    values = np.array(values, dtype=float)
    labels = [NAME_MAP.get(k, k) for k in ordered_keys]

    if dataset_name == "mito_em":
        ranking_values = np.array(values, copy=True)
        ranking_values[["-em" in key.lower() for key in ordered_keys]] = -np.inf
    else:
        ranking_values = values

    if metric.lower() == "cremi_score":
        colors = colormap_top3(ranking_values, descending=False)
    else:
        colors = colormap_top3(ranking_values)

    if dataset_name == "mito_em":
        alpha = [0.8 if "-em" not in key.lower() else 0.3 for key in ordered_keys]
    else:
        alpha = [0.8] * len(ordered_keys)

    bars = ax.bar([k for k in ordered_keys], [k for k in values], color=colors, edgecolor='black', linewidth=0.5)

    for bar, a in zip(bars, alpha):
        bar.set_alpha(a)

    # Add value labels on top of each bar
    for i, (bar, key) in enumerate(zip(bars, ordered_keys)):
        height = bar.get_height()
        is_greyed = dataset_name == "mito_em" and "-em" in key.lower()
        text_color = "grey" if is_greyed else "black"
        if height > 0:
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01, f'{height:.2f}',
                    ha='center', va='bottom', fontsize=FONT_SIZES["value"],
                    fontweight='bold', color=text_color)

    if dataset_name == "seymour":
        title = "Seymour"#:\nNucleus Segmentation"
    elif dataset_name == "mito_em":
        title = "MitoEM"#:\nMitochondrion Segmentation"
    elif dataset_name == "cremi":
        title = "CREMI"#\nNeurite Segmentation"
    else:
        title = dataset_name

    # Customize the chart
    ax.set_title(title, fontsize=FONT_SIZES["title"], fontweight='bold', y=0.85, pad=0)

    if dataset_name == "cremi" and metric.lower() == "cremi_score":
        ax.set_ylabel('CREMI Score', fontsize=FONT_SIZES["ylabel"])
        ax.set_ylim(0, 1.2)
    elif metric.lower() == "msa":
        ax.set_ylabel('mSA', fontsize=FONT_SIZES["ylabel"])
        ax.set_ylim(0, 0.7)
    else:
        ax.set_ylabel(metric, fontsize=FONT_SIZES["ylabel"])

    ax.grid(axis='y', alpha=0.3, linestyle='--')
    
    # Rotate x-axis labels by 45 degrees
    ax.set_xticks(np.arange(len(labels)))
    tick_colors = [
        "grey" if (dataset_name == "mito_em" and "-em" in key.lower()) else "black"
        for key in ordered_keys
    ]
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=FONT_SIZES["ticks"])
    for ticklabel, color in zip(ax.get_xticklabels(), tick_colors):
        ticklabel.set_color(color)


def plot_testset_averages(
    metrics_dicts,
    datasets,
    metrics,
    save_path=None,
):

    fig, axes = plt.subplots(
        nrows=1, ncols=3,
        figsize=(9, 3),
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


# ---------------- Example usage ----------------
if __name__ == "__main__":

    datasets = ["seymour", "mito_em", "cremi"]
    metrics = ["msa", "msa", "cremi_score"]

    metric_dicts = []

    for i, (dataset, metric) in enumerate(zip(datasets, metrics)):
        print(f"Loading {metric} for {dataset}...")
        input_dir = f"/Users/marei/git-repositories/micro-match/experiments/{dataset}/model_benchmarking/evaluation"
        metric_dict = load_metric_from_folder(input_dir, metric=metric)
        metric_dicts.append(metric_dict)

    plot_testset_averages(
        metric_dicts,
        datasets,
        metrics,
        save_path="supervised_results.pdf",
    )
