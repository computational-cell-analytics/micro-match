import pandas as pd
import matplotlib.pyplot as plt
import os
from glob import glob
import numpy as np
from matplotlib.patches import Patch

from plot_util import (
    SEMISUPERVISED,
    NAME_MAP,
    FONT_SIZES,
    load_metric_from_folder,
    colormap_top3,
    colormap_top1,
)


def plot_testset_results(metric_dict, dataset_name, metric, figsize=(12, 6), plot_all=False):

    if dataset_name == "mito_em":
    # force every key that contains 'microsam-em' to zero
        for k in metric_dict:
            if "-em" in k.lower():      # case‑insensitive match
                metric_dict[k] = 0.0

    if plot_all:
        ordered_keys = list(metric_dict.keys())
        values = [metric_dict[k] for k in ordered_keys]
        values = np.array(values, dtype=float)
        labels = ordered_keys
    else:
        ordered_keys = [k for k in NAME_MAP if k in metric_dict]
        values = [metric_dict[k] for k in ordered_keys]
        values = np.array(values, dtype=float)
        labels = [NAME_MAP.get(k, k) for k in ordered_keys]

    # Create the bar chart
    plt.figure(figsize=figsize)
    
    # Use a professional color scheme
    if metric.lower() == "cremi_score":
        colors = colormap_top3(values, descending=False)
    else:
        colors = colormap_top3(values)
    
    bars = plt.bar([k for k in ordered_keys], [k for k in values], color=colors, alpha=0.8, edgecolor='black', linewidth=0.5)
    for i, key in enumerate(ordered_keys):
        if key in SEMISUPERVISED:  # only these get the hatch
            bars[i].set_hatch('///')

    # Add value labels on top of each bar
    for i, bar in enumerate(bars):
        height = bar.get_height()
        if height > 0:  # only label bars with positive height
            plt.text(bar.get_x() + bar.get_width()/2., height + 0.01, f'{height:.3f}', 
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
    plt.title(title, fontsize=FONT_SIZES["title"], fontweight='bold', pad=20)
    plt.xlabel('Models', fontsize=FONT_SIZES["xlabel"])

    if dataset_name == "cremi" and metric.lower() == "cremi_score":
        plt.ylabel('Cremi Score', fontsize=FONT_SIZES["ylabel"])
        plt.ylim(0, 1.4)
    elif metric.lower() == "msa":
        plt.ylabel('mSA', fontsize=FONT_SIZES["ylabel"])
        plt.ylim(0, 1.0)
    else:
        plt.ylabel(metric, fontsize=FONT_SIZES["ylabel"])
    
    
    # Add grid for better readability
    plt.grid(axis='y', alpha=0.3, linestyle='--')
    
    # Rotate x-axis labels by 45 degrees
    plt.xticks(ticks=np.arange(len(labels)), labels=labels, rotation=45, ha='right', fontsize=FONT_SIZES["ticks"])

    # add legend
    legend_elements = [
        Patch(facecolor="#d9d9d9", edgecolor='black', hatch='',      label='Supervised'),
        Patch(facecolor="#d9d9d9", edgecolor='black', hatch='///',   label='Semi‑supervised')
    ]
    plt.legend(handles=legend_elements, loc='upper right', fontsize=FONT_SIZES["legend"])

    
    # Improve layout to prevent label cutoff
    plt.tight_layout()
    
    # Adjust bottom margin to make room for rotated labels
    # plt.subplots_adjust(bottom=0.25)

    save_path = f"plots/test_averages_{metric}_{dataset_name}.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Plot saved to: {save_path}")
    
    # Display the plot
    plt.show()


def plot_data_scaling_results(metric_dict, dataset_name, metric, figsize=(12, 6)):

    ordered_keys = sorted(
    (k for k in metric_dict.keys()),
    key=lambda k: (_suffix_order := {"2blocks":1, "3blocks":2, "4blocks":3}).get(
        next((s for s in _suffix_order if s in k), ""), 0)
    )

    values = [metric_dict[k] for k in ordered_keys]
    values = np.array(values, dtype=float)

    # Create the bar chart
    plt.figure(figsize=figsize)
    
    # Use a professional color scheme
    if metric.lower() == "cremi_score":
        colors = colormap_top1(values, descending=False)
    else:
        colors = colormap_top1(values)
    
    bars = plt.bar([k for k in ordered_keys], values, color=colors, alpha=0.8, edgecolor='black', linewidth=0.5)

    # Add value labels on top of each bar
    for i, bar in enumerate(bars):
        height = bar.get_height()
        if height > 0:  # only label bars with positive height
            plt.text(bar.get_x() + bar.get_width()/2., height + 0.01, f'{height:.3f}', 
                    ha='center', va='bottom', fontsize=FONT_SIZES["value"], fontweight='bold')

    if dataset_name == "seymour":
        title = r"Fruit Fly Larva Brain (Nucleus Segmentation): $\mu$Match ($\mu$SAM-em)"
    elif dataset_name == "mito_em":
        title = r"MitoEM (Mitochondria Segmentation): $\mu$Match ($\mu$SAM-lm)"
    elif dataset_name == "cremi":
        title = r"CREMI (Neuron Segmentation): FixMatch ($\mu$SAM-lm)"
    else:
        title = dataset_name
    
    # Customize the chart
    plt.title(title, fontsize=FONT_SIZES["title"], fontweight='bold', pad=20)
    plt.xlabel('# of train data blocks', fontsize=FONT_SIZES["xlabel"])

    if dataset_name == "cremi" and metric.lower() == "cremi_score":
        plt.ylabel('Cremi Score', fontsize=FONT_SIZES["ylabel"])
        plt.ylim(0, 1.4)
    elif metric.lower() == "msa":
        plt.ylabel('mSA', fontsize=FONT_SIZES["ylabel"])
        plt.ylim(0, 1.0)
    else:
        plt.ylabel(metric, fontsize=FONT_SIZES["ylabel"])
    
    # Add grid for better readability
    plt.grid(axis='y', alpha=0.3, linestyle='--')
    
    # Rotate x-axis labels by 45 degrees
    plt.xticks(ticks=np.arange(len(values)), labels=np.arange(1, len(values)+1), fontsize=FONT_SIZES["ticks"])

    # Improve layout to prevent label cutoff
    plt.tight_layout()

    save_path = f"plots/data_scaling_results_{metric}_{dataset_name}.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Plot saved to: {save_path}")
    
    # Display the plot
    plt.show()



# Example usage:
if __name__ == "__main__":
    # Update these paths with your actual values
    dataset_name = "mito_em" # "seymour", "mito_em", or "cremi"
    metric = "msa" # "msa" or "cremi_score"
    experiment = "data_scaling" # "model_benchmarking" or "data_scaling"

    input_dir = f"/Users/marei/git-repositories/micro-match/experiments/{dataset_name}/{experiment}/evaluation"

    metric_dict = load_metric_from_folder(input_dir, metric=metric)
    print(metric_dict)

    print(len(metric_dict), "models found in metric dict.")

    if experiment == "model_benchmarking":
        plot_testset_results(metric_dict, dataset_name=dataset_name, metric=metric) #, plot_all=True)
    elif experiment == "data_scaling":
        plot_data_scaling_results(metric_dict, dataset_name=dataset_name, metric=metric)