import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from plot_util import FONT_SIZES, PAPER_FIG_WIDTH, load_metric_from_folder, colormap_top3

# Model names as set by `model_name` in the domain_adaptation configs: (x label, hatch).
DOMAIN_ADAPTATION = {
    "mitonet": ("MitoNet", ""),
    "microsam": (r"$\mu$SAM-em", ""),
    "sam2-supervised": ("Supervised", ""),
    "fix-match-sam2-semisupervised": ("SSL", ""),
    "fix-match-sam2-da-semisupervised": ("SSDA", ""),
    "fix-match-sam2-da-unsupervised": ("UDA", ""),
}

# Extended plot: one bar each for zero-shot and supervised models, then one group per setting with one bar per method.
SINGLE_MODELS = {
    "mitonet": "MitoNet",
    "microsam": r"$\mu$SAM-em",
    "sam2-supervised": "Supervised",
}
SETTINGS = {
    "sam2-semisupervised": "SSL",
    "sam2-da-semisupervised": "SSDA",
    "sam2-da-unsupervised": "UDA",
}
METHODS = {
    "mean-teacher": ("Mean Teacher", "\\\\\\"),
    "fix-match": ("FixMatch", "///"),
    "uni-matchv2": ("UniMatch v2", "xxx"),
}


def _barplot_one_panel(ax, metric_dict, dataset_name, models, show_ylabel=True):

    ordered_keys = [k for k in models.keys() if k in metric_dict]
    values = [metric_dict[k] for k in ordered_keys]
    values = np.array(values, dtype=float)
    labels = [models[k][0] for k in ordered_keys]

    colors = colormap_top3(values)

    bars = ax.bar(np.arange(len(values)), values, color=colors, alpha=0.8, edgecolor='black', linewidth=0.5)
    for bar, key in zip(bars, ordered_keys):
        bar.set_hatch(models[key][1])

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


def _grouped_barplot_one_panel(ax, metric_dict, dataset_name, show_ylabel=True):
    """Plot single bars for SINGLE_MODELS, then one group per setting with one hatched bar per method."""
    bar_width = 0.35
    # Single bars keep the width / spacing ratio of the original plot (width 0.8 at step 1).
    single_width, single_step = 0.5, 0.625
    single_xs = np.arange(len(SINGLE_MODELS)) * single_step
    # All gaps (between single bars, before the first group and between groups) are equal.
    gap = single_step - single_width
    group_width = len(METHODS) * bar_width
    first_group_x = single_xs[-1] + single_width / 2 + gap + group_width / 2
    group_xs = first_group_x + (group_width + gap) * np.arange(len(SETTINGS))
    entries = [(x, name, "") for x, name in zip(single_xs, SINGLE_MODELS)]  # (x, model name, hatch)
    offsets = (np.arange(len(METHODS)) - (len(METHODS) - 1) / 2) * bar_width
    for gx, setting in zip(group_xs, SETTINGS):
        for offset, (method, (_, hatch)) in zip(offsets, METHODS.items()):
            entries.append((gx + offset, f"{method}-{setting}", hatch))
    entries = [e for e in entries if e[1] in metric_dict]

    values = np.array([metric_dict[name] for _, name, _ in entries], dtype=float)
    colors = colormap_top3(values)

    for (x, _, hatch), value, color in zip(entries, values, colors):
        ax.bar(x, value, width=bar_width if hatch else single_width, color=color, alpha=0.8,
               edgecolor="black", linewidth=0.5, hatch=hatch)
        ax.text(x, value + 0.01, f"{value:.3f}", ha="center", va="bottom",
                rotation=60, fontsize=FONT_SIZES["value"] - 1, fontweight="bold")

    ax.set_title(f"Dataset {dataset_name.capitalize()}", fontsize=FONT_SIZES["title"], fontweight='bold',
                 x=0.05, y=0.9, pad=0, loc='left')
    ax.set_ylabel('mSA' if show_ylabel else '', fontsize=FONT_SIZES["ylabel"])
    ax.set_ylim(0, 0.7)
    ax.grid(axis='y', alpha=0.3, linestyle='--')

    labels = [*SINGLE_MODELS.values(), *SETTINGS.values()]
    ax.set_xticks(np.concatenate([single_xs, group_xs]))
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=FONT_SIZES["ticks"])
    


def plot_da_results(
        metric_dicts, 
        datasets, 
        save_path=None,
        models=DOMAIN_ADAPTATION,
        figsize=(PAPER_FIG_WIDTH * 0.9, 6.5),
        grouped=False,
    ):
    """Plot one panel per dataset. `grouped=True` draws the extended plot and ignores `models`."""

    # The grouped plot has more bars per panel, so it uses two wider columns.
    ncols = 2 if grouped else 3
    fig, axes = plt.subplots(
        nrows=len(datasets) // ncols, ncols=ncols,
        figsize=figsize,
    )

    for idx, (metric_dict, dataset) in enumerate(zip(metric_dicts, datasets)):
        row = idx // ncols
        col = idx % ncols
        ax_sup = axes[row, col]
        if grouped:
            _grouped_barplot_one_panel(ax_sup, metric_dict, dataset_name=dataset, show_ylabel=(col == 0))
        else:
            _barplot_one_panel(
                ax_sup,
                metric_dict,
                dataset_name=dataset,
                models=models,
                show_ylabel=(col == 0),
            )
            # x labels are the same in all panels, so only the bottom row shows them.
            if row < len(datasets) // ncols - 1:
                ax_sup.tick_params(labelbottom=False)

    if grouped:
        legend_elements = [Patch(facecolor="white", edgecolor="black", hatch=hatch, label=label)
                           for label, hatch in METHODS.values()]
        fig.legend(handles=legend_elements, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(METHODS),
                   fontsize=FONT_SIZES["legend"])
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
    plot_da_results(
        metric_dicts,
        datasets=v2_dataset_names,
        save_path="plots/domain_adaptation_mito_extended.pdf",
        grouped=True,
        figsize=(PAPER_FIG_WIDTH, 11),
    )