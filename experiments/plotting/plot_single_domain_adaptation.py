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

DOMAIN_ADAPTATION = {
    "mitonet": "MitoNet",
    "microsam": r"$\mu$SAM-em",
    "sam-supervised": "Supervised (SAM)",
    "microsam-supervised": r"Supervised ($\mu$SAM-em)",
    "meanteacher-sam-semisupervised": "Semi-supervised (SAM)",
    "meanteacher-em-semisupervised": r"Semi-supervised ($\mu$SAM-em)",
    "meanteacher-sam-da-semisupervised": "DA semi-supervised (SAM)",
    "meanteacher-em-da-semisupervised": r"DA semi-supervised ($\mu$SAM-em)",
    "meanteacher-sam-da-unsupervised": "DA unsupervised (SAM)",
    "meanteacher-em-da-unsupervised": r"DA unsupervised ($\mu$SAM-em)",
}

def plot_testset_results(metric_dict, dataset_name, figsize=(12, 6)):

    ordered_keys = [k for k in DOMAIN_ADAPTATION.keys() if k in metric_dict]
    values = [metric_dict[k] for k in ordered_keys]
    values = np.array(values, dtype=float)
    labels = [DOMAIN_ADAPTATION.get(k, k) for k in ordered_keys]
    
    # Create the bar chart
    plt.figure(figsize=figsize)
    
    # Use a professional color scheme
    colors = colormap_top3(values)
    
    bars = plt.bar([k for k in ordered_keys], [k for k in values], color=colors, alpha=0.8, edgecolor='black', linewidth=0.5)

    for i, key in enumerate(ordered_keys):
        if "meanteacher" in key:
            bars[i].set_hatch('///')

    # Add value labels on top of each bar
    for i, bar in enumerate(bars):
        height = bar.get_height()
        if height > 0:  # only label bars with positive height
            plt.text(bar.get_x() + bar.get_width()/2., height + 0.01, f'{height:.3f}', 
                    ha='center', va='bottom', fontsize=FONT_SIZES["value"], fontweight='bold')
    
    # Customize the chart
    plt.title(f"MitoEM V2: Dataset {dataset_name.capitalize()}", fontsize=FONT_SIZES["title"], fontweight='bold', pad=20)
    plt.xlabel('Models', fontsize=FONT_SIZES["xlabel"])

    plt.ylabel('mSA', fontsize=FONT_SIZES["ylabel"])
    plt.ylim(0, 1.0)    
    
    # Add grid for better readability
    plt.grid(axis='y', alpha=0.3, linestyle='--')
    
    # Rotate x-axis labels by 45 degrees
    plt.xticks(ticks=np.arange(len(labels)), labels=labels, rotation=45, ha='right', fontsize=FONT_SIZES["ticks"])
    
    legend_elements = [
        Patch(facecolor="#d9d9d9", edgecolor='black', hatch='',      label='Pre-trained/Supervised'),
        Patch(facecolor="#d9d9d9", edgecolor='black', hatch='///',   label='MeanTeacher')
    ]
    plt.legend(handles=legend_elements, loc='upper right', fontsize=FONT_SIZES["legend"])

    # Improve layout to prevent label cutoff
    plt.tight_layout()
    
    # Adjust bottom margin to make room for rotated labels
    # plt.subplots_adjust(bottom=0.25)

    save_path = f"plots/test_averages_domain_adaptation_{dataset_name}.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Plot saved to: {save_path}")
    
    # Display the plot
    plt.show()



# Example usage:
if __name__ == "__main__":
    # Update these paths with your actual values
    dataset_name = "mito_em"
    v2_dataset_name = [ "beta", "jurkat", "macro", "podo", "pyra", "sperm", "stem"]

    for data in v2_dataset_name:
        input_dir = f"/Users/marei/git-repositories/micro-match/experiments/{dataset_name}/domain_adaptation/{data}/evaluation"

        metric_dict = load_metric_from_folder(input_dir, metric="msa")
        print(metric_dict)
        print(len(metric_dict), "models found in metric dict.")

        plot_testset_results(metric_dict, dataset_name=data)