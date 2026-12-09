import argparse
import os
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from plot_util import FONT_SIZES, PAPER_FIG_WIDTH, load_metric_from_folder, colormap_top1

METHODS = {"meanteacher": "MT", "uni-matchv2": "UM"}
BACKBONES = {"sam2": "SAM2", "dinov3": "DINOv3"}
N_SCHEDULES = 6
N_REPEATS = 3

FONTSIZE_EXTRA = 0


def _parse_key(key):
    """Parse a run name into (method, backbone, schedule).

    Keys look like '<method>-<backbone>-<schedule>-rep<r>', e.g. 'uni-matchv2-dinov3-6-rep3'.
    """
    method, backbone, schedule, _ = key.rsplit("-", 3)
    return method, backbone, int(schedule)


def _aggregate(metric_dict):
    """Average the repeated runs. Returns {(method, backbone, schedule): (mean, std)}."""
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
    labels = [
        r"1: $t_c$ = 0.5", r"2: $t_c$ = 0.7", r"3: $t_c$ = 0.9", r"4: decrease $t_c$",
        "5: increase $t_c$\n(1/2 training)", "6: increase $t_c$\n(full training)",
    ]

    width = 0.8 / len(groups)
    for s in range(1, N_SCHEDULES + 1):
        for g, (method, backbone) in enumerate(groups):
            if (method, backbone, s) not in stats:
                continue
            mean, std = stats[(method, backbone, s)]
            x = s - 1 + (g - (len(groups) - 1) / 2) * width
            ax.bar(
                x, mean, width=width, yerr=std, capsize=2, color=cmap(g),
                alpha=0.8, edgecolor="black", linewidth=0.5,
            )
            ax.text(
                x, mean + std + 0.01, f"{mean:.3f}", ha="center", va="bottom",
                rotation=90, fontsize=FONT_SIZES["value"],
            )

    ax.set_title(_title(dataset_name), fontsize=FONT_SIZES["title"]+FONTSIZE_EXTRA, fontweight='bold', x=0.05, y=0.97, va='top', pad=0, loc='left')

    if dataset_name == "cremi" and metric.lower() == "cremi_score":
        ax.set_ylabel('Average Cremi Score per method', fontsize=FONT_SIZES["ylabel"]+FONTSIZE_EXTRA)
        ax.set_ylim(0, 1.45)
    elif metric.lower() == "msa":
        ax.set_ylabel('Average mSA per method', fontsize=FONT_SIZES["ylabel"]+FONTSIZE_EXTRA)
        ax.set_ylim(0, 0.8)
    else:
        ax.set_ylabel(metric, fontsize=FONT_SIZES["ylabel"]+FONTSIZE_EXTRA)

    ax.grid(axis='y', alpha=0.3, linestyle='--')

    ax.set_xlim(-0.5, N_SCHEDULES - 0.5)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=FONT_SIZES["ticks"]+FONTSIZE_EXTRA)

    if show_legend:
        legend_patches = [Patch(facecolor=cmap(i), edgecolor='black', linewidth=0.5, label=group_labels[i])
                          for i in range(len(groups))]
        ax.legend(handles=legend_patches, loc='upper right', fontsize=FONT_SIZES["xlabel"])


def _title(dataset_name):
    if dataset_name == "mito_em":
        return "MitoEM:\nMitochondrion Segmentation"
    if dataset_name == "cremi":
        return "CREMI:\nNeurite Segmentation"
    return dataset_name


def _barplot_one_panel_averaged(ax, metric_dict, dataset_name, metric):
    """Average over all methods, backbones and repeats per schedule."""
    runs = defaultdict(list)
    for key, value in metric_dict.items():
        runs[_parse_key(key)[2]].append(value)

    schedules = range(1, N_SCHEDULES + 1)
    for s in schedules:
        print(f"  {dataset_name} schedule {s}: {np.mean(runs[s]) if runs[s] else np.nan:.3f} over {len(runs[s])} runs")
    values = np.array([np.mean(runs[s]) if runs[s] else np.nan for s in schedules])
    stds = np.array([np.std(runs[s]) if runs[s] else np.nan for s in schedules])
    labels = [
        r"$t_c$ = 0.5", r"$t_c$ = 0.7", r"$t_c$ = 0.9", r"decrease $t_c$",
        r"increase $t_c$ (1/2 training)", r"increase $t_c$ (full training)",
    ]

    # A lower CREMI score is better.
    colors = colormap_top1(values, descending=metric.lower() != "cremi_score")
    bars = ax.bar(
        np.arange(len(values)), values, yerr=stds, capsize=3, color=colors,
        alpha=0.8, edgecolor='black', linewidth=0.5,
    )
    for bar, std in zip(bars, stds):
        height = bar.get_height()
        if height > 0:
            ax.text(bar.get_x() + bar.get_width()/2., height + std + 0.01, f'{height:.3f}',
                    ha='center', va='bottom', fontsize=FONT_SIZES["value"], fontweight='bold')

    ax.set_title(_title(dataset_name), fontsize=FONT_SIZES["title"], fontweight='bold', y=0.97, va='top', pad=0)

    if dataset_name == "cremi" and metric.lower() == "cremi_score":
        ax.set_ylabel('Average Cremi Score', fontsize=FONT_SIZES["ylabel"])
        ax.set_ylim(0, 1.35)
    elif metric.lower() == "msa":
        ax.set_ylabel('Average mSA', fontsize=FONT_SIZES["ylabel"])
        ax.set_ylim(0, 0.75)
    else:
        ax.set_ylabel(metric, fontsize=FONT_SIZES["ylabel"])

    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.set_xlim(-0.5, N_SCHEDULES - 0.5)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=FONT_SIZES["ticks"])


def plot_ct_scheduling_averaged(metric_dicts, datasets, metrics, save_path=None):
    fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(PAPER_FIG_WIDTH, 6))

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
        nrows=1, ncols=2,
        figsize=(PAPER_FIG_WIDTH, 5.6),
    )

    for idx, (stats, dataset, metric) in enumerate(zip(stats_dicts, datasets, metrics)):
        _barplot_one_panel(
            axes[idx],
            stats,
            dataset_name=dataset,
            metric=metric,
            show_legend=(idx == 1),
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

    datasets = ["mito_em", "cremi"]
    metrics = ["msa", "cremi_score"]
    save_path = "plots/ct_scheduling_results.pdf"

    metric_dicts = []
    for dataset, metric in zip(datasets, metrics):
        print(f"Loading {metric} for {dataset}...")
        input_dir = f"/Users/marei/git-repositories/micro-match/experiments/{dataset}/ct_scheduling/repeats/evaluation"
        metric_dicts.append(load_metric_from_folder(input_dir, metric=metric))

    if args.averaged:
        plot_ct_scheduling_averaged(metric_dicts, datasets, metrics, save_path=save_path)
    else:
        stats_dicts = [_aggregate(metric_dict) for metric_dict in metric_dicts]
        for dataset, stats in zip(datasets, stats_dicts):
            print(f"{dataset}:")
            for (method, backbone, schedule), (mean, std) in sorted(stats.items()):
                print(f"  {method:12s} {backbone:7s} {schedule}: {mean:.3f} ± {std:.3f}")
        plot_ct_scheduling(stats_dicts, datasets, metrics, save_path=save_path)
