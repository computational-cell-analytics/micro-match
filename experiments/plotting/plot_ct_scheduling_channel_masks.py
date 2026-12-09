import argparse
import os
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from plot_util import FONT_SIZES, PAPER_FIG_WIDTH, load_metric_from_folder, colormap_top1

METHODS = {"meanteacher": "MT", "uni-matchv2": "UM"}
BACKBONES = {"sam2": "SAM2", "dinov3": "DINOv3"}
MASKS = ["single", "all"]
MASK_LABELS = {
    "seymour": ["foreground", "foreground and boundary"],
    "mito_em": ["foreground", "foreground and boundary"],
    "cremi": ["z-affinity", "all affinities"],
}
N_REPEATS = 3

FONTSIZE_EXTRA = 4


def _parse_key(key):
    """Parse a run name into (method, backbone, mask).

    Keys look like '<method>-<backbone>[-foreground|-z]-rep<r>', e.g. 'uni-matchv2-dinov3-foreground-rep3'.
    The '-foreground' (boundary targets) and '-z' (affinity targets) suffixes mask only the first channel ("single").
    Runs without suffix mask all channels ("all").
    """
    name = key.rsplit("-", 1)[0]
    suffix = next((s for s in ("-foreground", "-z") if name.endswith(s)), None)
    mask = "all" if suffix is None else "single"
    method, backbone = name.removesuffix(suffix or "").rsplit("-", 1)
    return method, backbone, mask


def _aggregate(metric_dict):
    """Average the repeated runs. Returns {(method, backbone, mask): (mean, std)}."""
    runs = defaultdict(list)
    for key, value in metric_dict.items():
        runs[_parse_key(key)].append(value)

    stats = {}
    for group, values in runs.items():
        if len(values) != N_REPEATS:
            print(f"Warning: {group} has {len(values)} runs instead of {N_REPEATS}.")
        stats[group] = (np.mean(values), np.std(values))
    return stats


def _barplot_one_panel(
    ax,
    stats,
    dataset_name,
    metric,
    show_legend=False,
):
    groups = [(m, b) for m in METHODS for b in BACKBONES]
    group_labels = [f"{METHODS[m]}-{BACKBONES[b]}" for m, b in groups]

    # tab20 alternates dark/light shades: MT in blue, UM in orange, light shade for DINOv3.
    cmap = plt.get_cmap("tab20")
    labels = MASK_LABELS[dataset_name]

    width = 0.8 / len(groups)
    for s, mask in enumerate(MASKS):
        for g, (method, backbone) in enumerate(groups):
            if (method, backbone, mask) not in stats:
                continue
            mean, std = stats[(method, backbone, mask)]
            x = s + (g - (len(groups) - 1) / 2) * width
            ax.bar(
                x, mean, width=width, yerr=std, capsize=2, color=cmap(g),
                alpha=0.8, edgecolor="black", linewidth=0.5,
            )
            ax.text(
                x, mean + std + 0.01, f"{mean:.3f}", ha="center", va="bottom",
                rotation=90, fontsize=FONT_SIZES["value"],
            )

    ax.set_title(_title(dataset_name), fontsize=FONT_SIZES["title"]+FONTSIZE_EXTRA, fontweight='bold', x=0.05, y=0.97, va='top', pad=0, loc='left')

    if metric.lower() == "cremi_score":
        ax.set_ylabel('Average Cremi Score per method', fontsize=FONT_SIZES["ylabel"]+FONTSIZE_EXTRA)
        ax.set_ylim(0, 1.4)
    elif metric.lower() == "msa":
        ax.set_ylabel('Average mSA per method', fontsize=FONT_SIZES["ylabel"]+FONTSIZE_EXTRA)
        ax.set_ylim(0, 0.9)
    else:
        ax.set_ylabel(metric, fontsize=FONT_SIZES["ylabel"]+FONTSIZE_EXTRA)

    ax.grid(axis='y', alpha=0.3, linestyle='--')

    ax.set_xlim(-0.5, len(MASKS) - 0.5)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=FONT_SIZES["ticks"]+FONTSIZE_EXTRA)

    if show_legend:
        legend_patches = [Patch(facecolor=cmap(i), edgecolor='black', linewidth=0.5, label=group_labels[i])
                          for i in range(len(groups))]
        ax.legend(handles=legend_patches, loc='upper right', fontsize=FONT_SIZES["xlabel"])


def _title(dataset_name):
    if dataset_name == "mito_em":
        return "MitoEM:\nMitochondrion Segmentation"
    if dataset_name == "seymour":
        return "Seymour:\nNucleus Segmentation"
    if dataset_name == "cremi":
        return "CREMI:\nNeurite Segmentation"
    return dataset_name


def _barplot_one_panel_averaged(ax, metric_dict, dataset_name, metric):
    """Average over all methods, backbones and repeats per mask option."""
    runs = defaultdict(list)
    for key, value in metric_dict.items():
        runs[_parse_key(key)[2]].append(value)

    for mask in MASKS:
        print(f"  {dataset_name} {mask}: {np.mean(runs[mask]):.3f} over {len(runs[mask])} runs")
    values = np.array([np.mean(runs[mask]) for mask in MASKS])
    stds = np.array([np.std(runs[mask]) for mask in MASKS])

    # A lower CREMI score is better.
    colors = colormap_top1(values, descending=metric.lower() != "cremi_score")
    bars = ax.bar(
        # Width 0.38 gives the same physical bar width as in plot_data_scaling.py.
        np.arange(len(values)), values, width=0.38, yerr=stds, capsize=3, color=colors,
        alpha=0.8, edgecolor='black', linewidth=0.5,
    )
    for bar, std in zip(bars, stds):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + std + 0.01, f'{height:.3f}',
                ha='center', va='bottom', fontsize=FONT_SIZES["value"], fontweight='bold')

    ax.set_title(_title(dataset_name), fontsize=FONT_SIZES["title"], fontweight='bold', y=0.97, va='top', pad=0)

    if metric.lower() == "cremi_score":
        ax.set_ylabel('Average Cremi Score', fontsize=FONT_SIZES["ylabel"])
        ax.set_ylim(0, 1.2)
    elif metric.lower() == "msa":
        ax.set_ylabel('Average mSA', fontsize=FONT_SIZES["ylabel"])
        ax.set_ylim(0, 0.85)
    else:
        ax.set_ylabel(metric, fontsize=FONT_SIZES["ylabel"])

    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.set_xlim(-0.5, len(MASKS) - 0.5)
    ax.set_xticks(np.arange(len(MASKS)))
    ax.set_xticklabels(MASK_LABELS[dataset_name], rotation=45, ha='right', fontsize=FONT_SIZES["ticks"])


def plot_ct_scheduling_averaged(metric_dicts, datasets, metrics, save_path=None):
    fig, axes = plt.subplots(nrows=1, ncols=len(datasets), figsize=(PAPER_FIG_WIDTH, 6))

    for idx, (metric_dict, dataset, metric) in enumerate(zip(metric_dicts, datasets, metrics)):
        _barplot_one_panel_averaged(axes[idx], metric_dict, dataset_name=dataset, metric=metric)

    fig.tight_layout()
    plt.show()

    if save_path is not None:
        root, _ = os.path.splitext(save_path)
        fig.savefig(root + "_average.pdf", bbox_inches="tight", dpi=300)

    return fig, axes


def plot_ct_scheduling(
    stats_dicts,
    datasets,
    metrics,
    save_path=None,
):

    fig, axes = plt.subplots(
        nrows=1, ncols=len(datasets),
        figsize=(22 * len(datasets) / 3, 7),
    )

    for idx, (stats, dataset, metric) in enumerate(zip(stats_dicts, datasets, metrics)):
        _barplot_one_panel(
            axes[idx],
            stats,
            dataset_name=dataset,
            metric=metric,
            show_legend=(idx == len(datasets) - 1),
        )

    fig.tight_layout()
    plt.show()

    if save_path is not None:
        fig.savefig(save_path, bbox_inches="tight", dpi=300)

    return fig, axes


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--averaged", action="store_true", help="Average over all methods and backbones.")
    args = parser.parse_args()

    datasets = ["seymour", "mito_em", "cremi"]
    metrics = ["msa", "msa", "cremi_score"]
    save_path = "plots/ct_scheduling_channel_masks_results.pdf"

    metric_dicts = []
    for dataset, metric in zip(datasets, metrics):
        print(f"Loading {metric} for {dataset}...")
        input_dir = f"/Users/marei/git-repositories/micro-match/experiments/{dataset}/ct_scheduling/channel_masks/evaluation"
        metric_dicts.append(load_metric_from_folder(input_dir, metric=metric))

    if args.averaged:
        plot_ct_scheduling_averaged(metric_dicts, datasets, metrics, save_path=save_path)
        plot_ct_scheduling_averaged(
            metric_dicts[1:], datasets[1:], metrics[1:],
            save_path=save_path.replace(".pdf", "_mito_em_cremi.pdf"),
        )
    else:
        stats_dicts = [_aggregate(metric_dict) for metric_dict in metric_dicts]
        for dataset, stats in zip(datasets, stats_dicts):
            print(f"{dataset}:")
            for (method, backbone, mask), (mean, std) in sorted(stats.items()):
                print(f"  {method:12s} {backbone:7s} {mask}: {mean:.3f} ± {std:.3f}")
        plot_ct_scheduling(stats_dicts, datasets, metrics, save_path=save_path)
        plot_ct_scheduling(
            stats_dicts[1:], datasets[1:], metrics[1:],
            save_path=save_path.replace(".pdf", "_mito_em_cremi.pdf"),
        )
