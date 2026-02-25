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


def _barplot_one_panel(
    ax,
    metric_dict,
    dataset_name,
    metric,
):
    if dataset_name == "mito_em":
    # force every key that contains 'microsam-em' to zero
        for k in metric_dict:
            if "-em" in k.lower():
                metric_dict[k] = 0.0

    ordered_keys = [k for k in SEMISUPERVISED if k in metric_dict]
    values = [metric_dict[k] for k in ordered_keys]
    values = np.array(values, dtype=float)
    labels = [NAME_MAP.get(k, k) for k in ordered_keys]

    backbones = [k for k in BACKBONES.keys()]
    values_backbones = [metric_dict[k] for k in backbones]

    if metric.lower() == "cremi_score":
        colors = colormap_top3(values, descending=False)
    else:
        colors = colormap_top3(values)

    bars = ax.bar([k for k in ordered_keys], [k for k in values], color=colors, alpha=0.8, edgecolor='black', linewidth=0.5)

    for i, key in enumerate(ordered_keys):
        if key in SEMISUPERVISED:  # only these get the hatch
            bars[i].set_hatch('///')

    # Add value labels on top of each bar
    for i, bar in enumerate(bars):
        height = bar.get_height()
        if height > 0:  # only label bars with positive height
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01, f'{height:.3f}', 
                    ha='center', va='bottom', fontsize=FONT_SIZES["value"], fontweight='bold')

    if dataset_name == "seymour":
        title = "Fruit Fly Larva Brain (Nucleus Segmentation)"
    elif dataset_name == "mito_em":
        title = "MitoEM (Mitochondria Segmentation)"
    elif dataset_name == "cremi":
        title = "CREMI (Neuron Segmentation)"
    else:
        title = dataset_name

    # Customize the chart
    ax.set_title(title, fontsize=FONT_SIZES["title"], fontweight='bold', pad=20)
    ax.set_xlabel('Models', fontsize=FONT_SIZES["xlabel"])

    if dataset_name == "cremi" and metric.lower() == "cremi_score":
        ax.set_ylabel('Cremi Score', fontsize=FONT_SIZES["ylabel"])
        # ax.set_ylim(0, 1.4)
    elif metric.lower() == "msa":
        ax.set_ylabel('mSA', fontsize=FONT_SIZES["ylabel"])
        ax.set_ylim(0, 1.0)
    else:
        ax.set_ylabel(metric, fontsize=FONT_SIZES["ylabel"])

    ax.grid(axis='y', alpha=0.3, linestyle='--')
    
    # Rotate x-axis labels by 45 degrees
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=FONT_SIZES["ticks"])

    legend_elements = [
        Patch(facecolor="#d9d9d9", edgecolor='black', hatch='',      label='Supervised'),
        Patch(facecolor="#d9d9d9", edgecolor='black', hatch='///',   label='Semi‑supervised')
    ]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=FONT_SIZES["legend"])


def plot_testset_averages(
    metrics_dicts,
    datasets,
    metrics,
    save_path="f1_three_datasets_split.png",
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
        save_path="test_averages.png",
    )
