import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from plot_util import (
    SUPERVISED,
    SEMISUPERVISED,
    BACKBONES,
    NAME_MAP,
    FONT_SIZES,
    load_metric_from_folder,
    colormap_top3,
)

FONTSIZE_EXTRA = 4

def _barplot_one_panel(
    ax,
    metric_dict,
    dataset_name,
    metric,
):

    # if dataset_name == "mito_em":
    # # force every key that contains 'microsam-em' to zero
    #     metric_dict["unetr-microsam-em"] = 0.0
    #     metric_dict["fix-match-unetr-em"] = 0.0
    #     metric_dict["mean-teacher-unetr-em"] = 0.0
    #     metric_dict["micromatch-em"] = 0.0

    ordered_keys = [k for k in SEMISUPERVISED if k in metric_dict]
    values = [metric_dict[k] for k in ordered_keys]
    values = np.array(values, dtype=float)
    labels = [NAME_MAP.get(k, k) for k in ordered_keys]

    backbones = BACKBONES
    values_backbones = [metric_dict[k] for k in backbones]
    labels_backbones = [NAME_MAP.get(k, k) for k in backbones]

    if dataset_name == "mito_em":
        ranking_values = np.array(values, copy=True)
        ranking_values[["-em" in key.lower() for key in ordered_keys]] = -np.inf
    else:
        ranking_values = values

    x = np.arange(len(labels))
    bar_width = 0.425
    pos_sup = x - bar_width/2
    pos_semi = x + bar_width/2
    

    if metric.lower() == "cremi_score":
        colors = colormap_top3(ranking_values, descending=False)
    else:
        colors = colormap_top3(ranking_values)

    if dataset_name == "mito_em":
        alpha = [0.8 if "-em" not in key.lower() else 0.3 for key in ordered_keys]
        alpha_backbones = [0.8 if "-em" not in key.lower() else 0.3 for key in ordered_keys]
    else:
        alpha = [0.8] * len(ordered_keys)
        alpha_backbones = [0.8] * len(ordered_keys)

    bars = ax.bar(pos_semi, values, width=bar_width, color=colors, alpha=0.8, edgecolor='black', linewidth=0.5, hatch='///', label='Semi‑supervised')
    bars_backbones = ax.bar(pos_sup, values_backbones, width=bar_width, color="#d9d9d9", alpha=0.8, edgecolor='black', linewidth=0.5, label='Supervised')

    for bar, a in zip(bars, alpha):
        bar.set_alpha(a)

    for bar, a in zip(bars_backbones, alpha_backbones):
        bar.set_alpha(a)

    # Add value labels on top of each bar
    for i, (bar, key) in enumerate(zip(bars_backbones, ordered_keys)):
        height = bar.get_height()
        is_greyed = dataset_name == "mito_em" and "-em" in key.lower()
        text_color = "grey" if is_greyed else "black"
        if height > 0:  # only label bars with positive height
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01, f'{height:.3f}', 
                    ha='center', va='bottom', fontsize=FONT_SIZES["value"], fontweight='bold', color=text_color)
            
    for i, (bar, key) in enumerate(zip(bars, ordered_keys)):
        height = bar.get_height()
        is_greyed = dataset_name == "mito_em" and "-em" in key.lower()
        text_color = "grey" if is_greyed else "black"
        if height > 0:  # only label bars with positive height
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01, f'{height:.3f}', 
                    ha='center', va='bottom', fontsize=FONT_SIZES["value"], fontweight='bold', color=text_color)

    if dataset_name == "seymour":
        title = "Seymour: Nucleus Segmentation"
    elif dataset_name == "mito_em":
        title = "MitoEM: Mitochondrion Segmentation"
    elif dataset_name == "cremi":
        title = "CREMI: Neurite Segmentation"
    else:
        title = dataset_name

    # Customize the chart
    ax.set_title(title, fontsize=FONT_SIZES["title"]+FONTSIZE_EXTRA, fontweight='bold', y=0.9, pad=0)

    if dataset_name == "cremi" and metric.lower() == "cremi_score":
        ax.set_ylabel('Cremi Score', fontsize=FONT_SIZES["ylabel"]+FONTSIZE_EXTRA)
        ax.set_ylim(0, 1.4)
    elif metric.lower() == "msa":
        ax.set_ylabel('mSA', fontsize=FONT_SIZES["ylabel"]+FONTSIZE_EXTRA)
        ax.set_ylim(0, 1.0)
    else:
        ax.set_ylabel(metric, fontsize=FONT_SIZES["ylabel"]+FONTSIZE_EXTRA)

    ax.grid(axis='y', alpha=0.3, linestyle='--')
    
    # Rotate x-axis labels by 45 degrees
    ax.set_xticks(np.arange(len(labels)))
    tick_colors = [
        "grey" if (dataset_name == "mito_em" and "-em" in key.lower()) else "black"
        for key in ordered_keys
    ]
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=FONT_SIZES["ticks"]+FONTSIZE_EXTRA)
    for ticklabel, color in zip(ax.get_xticklabels(), tick_colors):
        ticklabel.set_color(color)
    
    # Increase y-axis tick fontsize
    ax.tick_params(axis='y', labelsize=FONT_SIZES["ticks"])

    legend_elements = [
        Patch(facecolor="#d9d9d9", edgecolor='black', hatch='',      label='Supervised'),
        Patch(facecolor="#d9d9d9", edgecolor='black', hatch='///',   label='Semi‑supervised')
    ]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=FONT_SIZES["legend"]+FONTSIZE_EXTRA)


def plot_testset_averages(
    metrics_dicts,
    datasets,
    metrics,
    save_path=None,
):

    fig, axes = plt.subplots(
        nrows=3, ncols=1,
        figsize=(12, 18),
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
        input_dir = f"/Users/marei/git-repositories/micro-match/experiments/{dataset}/model_benchmarking/evaluation"
        metric_dict = load_metric_from_folder(input_dir, metric=metric)
        metric_dicts.append(metric_dict)

    plot_testset_averages(
        metric_dicts,
        datasets,
        metrics,
        save_path="plots/test_averages.pdf",
    )
