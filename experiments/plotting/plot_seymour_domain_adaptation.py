import os

import numpy as np
import matplotlib.pyplot as plt

from plot_util import FONT_SIZES, PAPER_FIG_WIDTH, load_metric_from_folder, colormap_top3

# Model names as set by `model_name` in the domain_adaptation configs: (x label, hatch).
DOMAIN_ADAPTATION = {
    "nucleonet": ("NucleoNet", ""),
    "microsam": (r"$\mu$SAM-em", ""),
    "sam-supervised": ("Supervised", "..."),
    "uni-matchv2-sam-semisupervised": ("SSL", "ooo"),
    "uni-matchv2-sam-da-semisupervised": ("SSDA", "///"),
    "uni-matchv2-sam-da-unsupervised": ("UDA", "\\\\\\"),
}

def _barplot_one_panel(ax, metric_dict, dataset_name, show_ylabel=True):

    ordered_keys = [k for k in DOMAIN_ADAPTATION.keys() if k in metric_dict]
    values = [metric_dict[k] for k in ordered_keys]
    values = np.array(values, dtype=float)
    labels = [DOMAIN_ADAPTATION[k][0] for k in ordered_keys]

    # muSAM-em was trained on Platynereis, so it is greyed out and excluded from the ranking there.
    is_greyed = np.array([dataset_name == "platy" and k == "microsam" for k in ordered_keys])
    colors = colormap_top3(np.where(is_greyed, -np.inf, values))

    bars = ax.bar(np.arange(len(values)), values, color=colors, alpha=0.8, edgecolor='black', linewidth=0.5)

    # Add value labels on top of each bar
    for bar, greyed in zip(bars, is_greyed):
        if greyed:
            bar.set_alpha(0.3)
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.01, f'{height:.3f}', 
                ha='center', va='bottom', fontsize=FONT_SIZES["value"], fontweight='bold',
                color="grey" if greyed else "black")
    
    # Customize the chart
    if dataset_name == "fafb":
        ax.set_title(f"Dataset FAFB", fontsize=FONT_SIZES["title"], fontweight='bold', x=0.05, y=0.9, pad=0, loc='left')
        ax.set_ylabel('mSA', fontsize=FONT_SIZES["ylabel"])
    else:
        ax.set_title(f"Dataset {dataset_name.capitalize()}", fontsize=FONT_SIZES["title"], fontweight='bold', x=0.05, y=0.9, pad=0, loc='left')

    if show_ylabel:
        ax.set_ylabel('mSA', fontsize=FONT_SIZES["ylabel"])
    else:
        ax.set_ylabel('')
    ax.set_ylim(0, 1.0)    
    
    # Add grid for better readability
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    
    # Rotate x-axis labels by 45 degrees
    ax.set_xticks(ticks=np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=FONT_SIZES["ticks"])
    for label, greyed in zip(ax.get_xticklabels(), is_greyed):
        if greyed:
            label.set_color("grey")
    


def plot_da_results(
        metric_dicts, 
        datasets, 
        save_path=None,
        latex_width=1.0,
        ncols=2,
        height=None,
    ):

    nrows = (len(datasets) + ncols - 1) // ncols
    width = PAPER_FIG_WIDTH * latex_width
    fig, axes = plt.subplots(
        nrows=nrows, ncols=ncols,
        figsize=(width, height or width / ncols * nrows),
        squeeze=False,
    )

    for idx, (metric_dict, dataset) in enumerate(zip(metric_dicts, datasets)):
        row = idx // ncols
        col = idx % ncols
        ax_sup = axes[row, col]
        _barplot_one_panel(
            ax_sup, 
            metric_dict,
            dataset_name=dataset,
            show_ylabel=(col == 0),
        )
        # x labels are the same in all panels, so only the bottom row shows them.
        if row < nrows - 1:
            ax_sup.tick_params(labelbottom=False)

    fig.tight_layout()
    plt.show()

    if save_path is not None:
        fig.savefig(save_path, bbox_inches="tight", dpi=300)
        root, _ = os.path.splitext(save_path)
        fig.savefig(root + ".svg", bbox_inches="tight")

    return fig, axes



# Example usage:
if __name__ == "__main__":
    # Update these paths with your actual values
    dataset_name = "seymour"
    v2_dataset_names = ["fafb", "microns", 'igor', 'platy']

    metric_dicts = []

    for i, dataset in enumerate(v2_dataset_names):
        print(f"Loading metrics for {dataset}...")
        input_dir = f"/Users/marei/git-repositories/micro-match/experiments/{dataset_name}/domain_adaptation/{dataset}/evaluation"
        metric_dict = load_metric_from_folder(input_dir, metric="msa")
        print(len(metric_dict), "models found in metric dict.")

        metric_dicts.append(metric_dict)

    plot_da_results(
        metric_dicts,
        datasets=v2_dataset_names,
        save_path="plots/domain_adaptation_nuclei.pdf",
        latex_width=0.64,
        # Gives the panels the same shape as in domain_adaptation_mito.
        height=6.6,
    )
