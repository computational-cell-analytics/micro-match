import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from plot_util import FONT_SIZES, load_metric_from_folder, colormap_top3

# Model names as set by `model_name` in the domain_adaptation configs: (x label, hatch).
DOMAIN_ADAPTATION = {
    "mitonet": ("MitoNet", ""),
    "microsam": (r"$\mu$SAM-em", ""),
    "sam2-supervised": ("Supervised", "..."),
    "fix-match-sam2-semisupervised": ("Semi-supervised", "ooo"),
    "fix-match-sam2-da-semisupervised": ("SSDA", "///"),
    "fix-match-sam2-da-unsupervised": ("UDA", "\\\\\\"),
}

def _barplot_one_panel(ax, metric_dict, dataset_name, show_ylabel=True):

    ordered_keys = [k for k in DOMAIN_ADAPTATION.keys() if k in metric_dict]
    values = [metric_dict[k] for k in ordered_keys]
    values = np.array(values, dtype=float)
    labels = [DOMAIN_ADAPTATION[k][0] for k in ordered_keys]

    colors = colormap_top3(values)

    bars = ax.bar(np.arange(len(values)), values, color=colors, alpha=0.8, edgecolor='black', linewidth=0.5)
    for bar, key in zip(bars, ordered_keys):
        bar.set_hatch(DOMAIN_ADAPTATION[key][1])

    # Add value labels on top of each bar
    for i, bar in enumerate(bars):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.01, f'{height:.3f}',
                ha='center', va='bottom', fontsize=FONT_SIZES["value"], fontweight='bold')
    
    # Customize the chart
    ax.set_title(f"Dataset {dataset_name.capitalize()}", fontsize=FONT_SIZES["title"], fontweight='bold', x=0.05, y=0.9, pad=0, loc='left')

    if show_ylabel:
        ax.set_ylabel('mSA', fontsize=FONT_SIZES["ylabel"])
    else:
        ax.set_ylabel('')
    ax.set_ylim(0, 0.7)    
    
    # Add grid for better readability
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    
    # Rotate x-axis labels by 45 degrees
    ax.set_xticks(ticks=np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=FONT_SIZES["ticks"])
    
    if dataset_name == "macro":
        legend_elements = [
            Patch(facecolor="#d9d9d9", edgecolor='black', hatch='', label='Zero-shot'),
            Patch(facecolor="#d9d9d9", edgecolor='black', hatch='...', label='Supervised'),
            Patch(facecolor="#d9d9d9", edgecolor='black', hatch='ooo', label='Semi-supervised'),
            Patch(facecolor="#d9d9d9", edgecolor='black', hatch='///', label='SSDA'),
            Patch(facecolor="#d9d9d9", edgecolor='black', hatch='\\\\\\', label='UDA'),
        ]
        ax.legend(handles=legend_elements, loc='upper right', fontsize=FONT_SIZES["legend"])


def plot_da_results(
        metric_dicts, 
        datasets, 
        save_path=None,
    ):

    fig, axes = plt.subplots(
        nrows=2, ncols=3,
        figsize=(14, 10),
    )

    for idx, (metric_dict, dataset) in enumerate(zip(metric_dicts, datasets)):
        row = idx // 3
        col = idx % 3
        ax_sup = axes[row, col]
        _barplot_one_panel(
            ax_sup, 
            metric_dict,
            dataset_name=dataset,
            show_ylabel=(col == 0),
        )

    # legend_elements = [
    #     Patch(facecolor="#d9d9d9", edgecolor='black', hatch='', label='Pre-trained'),
    #     Patch(facecolor="#d9d9d9", edgecolor='black', hatch='...', label='Supervised'),
    #     Patch(facecolor="#d9d9d9", edgecolor='black', hatch='ooo', label='Semi-supervised'),
    #     Patch(facecolor="#d9d9d9", edgecolor='black', hatch='///', label='SSDA'),
    #     Patch(facecolor="#d9d9d9", edgecolor='black', hatch='\\\\\\', label='UDA'),
    # ]
    # ax.legend(handles=legend_elements, loc='upper right', fontsize=FONT_SIZES["legend"])
    # fig.legend(handles=legend_elements, loc='lower center', fontsize=FONT_SIZES["legend"])
    # plt.tight_layout(rect=[0, 0.1, 1, 0.95])
    fig.tight_layout()
    plt.show()

    if save_path is not None:
        fig.savefig(save_path, bbox_inches="tight", dpi=300)

    return fig, axes



# Example usage:
if __name__ == "__main__":
    # Update these paths with your actual values
    dataset_name = "mito_em"
    v2_dataset_names = [ "beta", "jurkat", "macro", "podo", "sperm", "stem"]

    metric_dicts = []

    for i, dataset in enumerate(v2_dataset_names):
        print(f"Loading metrics for {dataset}...")
        input_dir = f"/Users/marei/git-repositories/micro-match/experiments/mito_em/domain_adaptation/{dataset}/evaluation"
        metric_dict = load_metric_from_folder(input_dir, metric="msa")
        print(len(metric_dict), "models found in metric dict.")

        metric_dicts.append(metric_dict)

    plot_da_results(
        metric_dicts,
        datasets=v2_dataset_names,
        save_path="plots/domain_adaptation_mito.pdf"
    )