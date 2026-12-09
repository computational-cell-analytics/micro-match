import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from plot_util import FONT_SIZES, PAPER_FIG_WIDTH

INPUT_DIR = "/Users/marei/git-repositories/micro-match/experiments/cellmaps/an_isotropic"
MODELS = {"unet": "UNet", "sam": "SAM", "microsam": r"$\mu$SAM", "sam2": "SAM2", "microsam2": r"$\mu$SAM2"}
ORGANELLES = {"mito": "Mitochondria", "er": "ER"}
# (label, CSV prefix of the organelle name, bar color)
DATA_TYPES = [("isotropic", "", "#1f77b4"), ("anisotropic", "an", "#ff7f0e")]


def load_mean(model, organelle, prefix, metric):
    """Mean of `metric` over all test crops in `<model>-<prefix><organelle>_test_results.csv`."""
    return pd.read_csv(f"{INPUT_DIR}/{model}-{prefix}{organelle}_test_results.csv")[metric].mean()


def _barplot_one_panel(ax, organelle, metric, show_ylabel=True, show_legend=False):
    x = np.arange(len(MODELS))
    width = 0.42

    values = np.array([[load_mean(m, organelle, prefix, metric) for m in MODELS] for _, prefix, _ in DATA_TYPES])

    for d, (_, _, color) in enumerate(DATA_TYPES):
        bars = ax.bar(
            x + (d - 0.5) * width, values[d], width, color=color,
            alpha=0.8, edgecolor="black", linewidth=0.5,
        )
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2., height + 0.01, f"{height:.3f}",
                    ha="center", va="bottom", fontsize=FONT_SIZES["value"], fontweight="bold")

    ax.set_title(ORGANELLES[organelle], fontsize=FONT_SIZES["title"], fontweight="bold",
                 x=0.05, y=0.9, pad=0, loc="left")
    ax.set_ylabel("Dice" if show_ylabel else "", fontsize=FONT_SIZES["ylabel"])
    ax.set_ylim(0, 1.2)
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.set_xticks(x)
    ax.set_xticklabels(MODELS.values(), rotation=45, ha="right", fontsize=FONT_SIZES["ticks"])

    if show_legend:
        handles = [Patch(facecolor=color, alpha=0.8, edgecolor="black", linewidth=0.5, label=label)
                   for label, _, color in DATA_TYPES]
        ax.legend(handles=handles, loc="upper right", fontsize=FONT_SIZES["legend"])


def plot_an_isotropic(metric="dice_fg", save_path=None):
    fig, axes = plt.subplots(nrows=1, ncols=len(ORGANELLES), figsize=(PAPER_FIG_WIDTH, 4.3))

    for idx, organelle in enumerate(ORGANELLES):
        _barplot_one_panel(
            axes[idx], organelle, metric,
            show_ylabel=(idx == 0),
            show_legend=(idx == len(ORGANELLES) - 1),
        )

    fig.tight_layout()
    plt.show()

    if save_path is not None:
        fig.savefig(save_path, bbox_inches="tight", dpi=300)

    return fig, axes


if __name__ == "__main__":
    plot_an_isotropic(save_path="plots/cellmaps_an_isotropic_results.pdf")
