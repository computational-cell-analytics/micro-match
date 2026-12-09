import os
import glob
import pandas as pd
import numpy as np


SUPERVISED = {
    "unet-from-scratch": "UNet",
    "sam": "SAM",
    "microsam-lm": r"$\mu$SAM-lm",
    "microsam-em": r"$\mu$SAM-em",
    "sam2": "SAM2",
    "microsam2": r"$\mu$SAM2",
    "dinov2": "DINOv2",
    "dinov3": "DINOv3",
}

SEMISUPERVISED = {
    "mean-teacher": "MT (UNet)",
    "fix-match": "FM (UNet)",
    "mean-teacher-unetr-sam": "MT (SAM)",
    "mean-teacher-unetr-lm": r"MT ($\mu$SAM-lm)",
    "mean-teacher-unetr-em": r"MT ($\mu$SAM-em)",
    "fix-match-unetr-sam": "FM (SAM)",
    "fix-match-unetr-lm": r"FM ($\mu$SAM-lm)",
    "fix-match-unetr-em": r"FM ($\mu$SAM-em)",
    "micromatch-sam": r"UM (SAM)",
    "micromatch-lm": r"UM ($\mu$SAM-lm)",
    "micromatch-em": r"UM ($\mu$SAM-em)",
}

BACKBONES = [
    "unet-from-scratch",
    "unet-from-scratch",
    "unetr-sam",
    "unetr-microsam-lm",
    "unetr-microsam-em",
    "unetr-sam",
    "unetr-microsam-lm",
    "unetr-microsam-em",
    "unetr-sam",
    "unetr-microsam-lm",
    "unetr-microsam-em",
]

NAME_MAP = {**SUPERVISED, **SEMISUPERVISED}

FONT_SIZES = {
    "title"      : 14,   # plot title
    "xlabel"     : 12,   # x‑axis label
    "ylabel"     : 12,   # y‑axis label
    "ticks"      : 12,   # x‑ and y‑tick labels
    "value"      : 8,   # numbers printed on top of the bars
    "legend"     : 12,   # legend text
    "suptitle"   : 16,   # figure‑wide title (if you use plt.suptitle)
}

# Figure width (inches) for a figure included with width=\linewidth in the paper.
# Use PAPER_FIG_WIDTH * <latex width fraction> as figure width, so the printed font sizes match across figures.
PAPER_FIG_WIDTH = 12

def load_metric_from_folder(
    input_dir,
    metric="msa",
):
    csv_paths = glob.glob(os.path.join(input_dir, "*.csv"))

    metric_dict = {}
    for path in csv_paths:
        model_name = os.path.basename(path).replace("_test_results.csv", "")
        model_name = model_name.removeprefix("unetr-")
        df = pd.read_csv(path)
        if metric not in df.columns:
            print(f"Warning: {metric} not found in {path}. Available columns: {df.columns}")
        metric_dict[model_name] = df[df["dataset"] == "all-averaged"][metric].values[0]

    return metric_dict


def colormap_top3(values, descending=True):
    """
    Return a colour list where the three highest values get special blues.
    """
    # default colour for all bars
    color_rest = "#d9d9d9"
    color_top1 = "#1f77b4"
    color_top2 = "#6baed6"
    color_top3 = "#c6dbef"

    colors = [color_rest] * len(values)

    if len(values):
        # make sure we are sorting numbers, not strings
        scores = np.array(values, dtype=float)
        # indices of scores sorted
        if descending:
            top_idx = np.argsort(-scores)[:3]          # up to three indices
        else:
            top_idx = np.argsort(scores)[:3]          # up to three indices
        if len(top_idx) > 0:
            colors[top_idx[0]] = color_top1
        if len(top_idx) > 1:
            colors[top_idx[1]] = color_top2
        if len(top_idx) > 2:
            colors[top_idx[2]] = color_top3
    return colors


def colormap_top1(values, descending=True):
    """
    Return a colour list where the highest value gets a special blue.
    """
    # default colour for all bars
    color_rest = "#d9d9d9"
    color_top1 = "#1f77b4"

    colors = [color_rest] * len(values)

    if len(values):
        # make sure we are sorting numbers, not strings
        scores = np.array(values, dtype=float)
        # indices of scores sorted descending
        if descending:
            top_idx = np.argsort(-scores)[:1]          # up to one index
        else:
            top_idx = np.argsort(scores)[:1]          # up to one index
        if len(top_idx) > 0:
            colors[top_idx[0]] = color_top1
    return colors