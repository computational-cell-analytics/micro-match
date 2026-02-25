import os
import glob
import pandas as pd
import numpy as np

# SUPERVISED = {
#     "unet-from-scratch": "UNet",
#     "unetr-sam": "UNETR (SAM)",
#     "unetr-microsam-lm": r"UNETR ($\mu$SAM-lm)",
#     "unetr-microsam-em": r"UNETR ($\mu$SAM-em)",
#     "unetr-sam2": "UNETR (SAM2)",
#     "unetr-dinov2": "UNETR (DINOv2)",
#     "unetr-dinov3": "UNETR (DINOv3)",
# }

SUPERVISED = {
    "unet-from-scratch": "UNet",
    "unetr-sam": "SAM",
    "unetr-microsam-lm": r"$\mu$SAM-lm",
    "unetr-microsam-em": r"$\mu$SAM-em",
    "unetr-sam2": "SAM2",
    "unetr-dinov2": "DINOv2",
    "unetr-dinov3": "DINOv3",
}

SEMISUPERVISED = {
    "fix-match": "FixMatch",
    "mean-teacher": "MeanTeacher",
    "fix-match-unetr-sam": "FixMatch (SAM)",
    "fix-match-unetr-lm": r"FixMatch ($\mu$SAM-lm)",
    "fix-match-unetr-em": r"FixMatch ($\mu$SAM-em)",
    "mean-teacher-unetr-sam": "MeanTeacher (SAM)",
    "mean-teacher-unetr-lm": r"MeanTeacher ($\mu$SAM-lm)",
    "mean-teacher-unetr-em": r"MeanTeacher ($\mu$SAM-em)",
    "micromatch-sam": r"$\mu$Match (SAM)",
    "micromatch-lm": r"$\mu$Match ($\mu$SAM-lm)",
    "micromatch-em": r"$\mu$Match ($\mu$SAM-em)",
}

BACKBONES = {
    "unet-from-scratch": "UNet",
    "unet-from-scratch": "UNet",
    "unetr-sam": "UNETR (SAM)",
    "unetr-microsam-lm": r"UNETR ($\mu$SAM-lm)",
    "unetr-microsam-em": r"UNETR ($\mu$SAM-em)",
    "unetr-sam": "UNETR (SAM)",
    "unetr-microsam-lm": r"UNETR ($\mu$SAM-lm)",
    "unetr-microsam-em": r"UNETR ($\mu$SAM-em)",
    "unetr-sam": "UNETR (SAM)",
    "unetr-microsam-lm": r"UNETR ($\mu$SAM-lm)",
    "unetr-microsam-em": r"UNETR ($\mu$SAM-em)",
}

NAME_MAP = {**SUPERVISED, **SEMISUPERVISED}

FONT_SIZES = {
    "title"      : 16,   # plot title
    "xlabel"     : 12,   # x‑axis label
    "ylabel"     : 12,   # y‑axis label
    "ticks"      : 11,   # x‑ and y‑tick labels
    "value"      : 10,   # numbers printed on top of the bars
    "legend"     : 11,   # legend text
    "suptitle"   : 18,   # figure‑wide title (if you use plt.suptitle)
}

def load_metric_from_folder(
    input_dir,
    metric="msa",
):
    csv_paths = glob.glob(os.path.join(input_dir, "*.csv"))

    metric_dict = {}
    for path in csv_paths:
        model_name = os.path.basename(path).replace("_test_results.csv", "")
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