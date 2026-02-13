
SUPERVISED = {
    "unet-from-scratch": "UNet",
    "unetr-sam": "UNETR (SAM)",
    "unetr-microsam-lm": "UNETR (microSAM-lm)",
    "unetr-microsam-em": "UNETR (microSAM-em)",
    "unetr-sam2": "UNETR (SAM2)",
    "unetr-dinov2": "UNETR (DINOv2)",
    "unetr-dinov3": "UNETR (DINOv3)",
}

SEMISUPERVISED = {
    "fix-match": "FixMatch",
    "mean-teacher": "MeanTeacher",
    "fix-match-unetr-sam": "FixMatch + UNETR (SAM)",
    "fix-match-unetr-microsam-lm": "FixMatch + UNETR (microSAM-lm)",
    "fix-match-unetr-microsam-em": "FixMatch + UNETR (microSAM-em)",
    "mean-teacher-unetr-sam": "MeanTeacher + UNETR (SAM)",
    "mean-teacher-unetr-microsam-lm": "MeanTeacher + UNETR (microSAM-lm)",
    "mean-teacher-unetr-microsam-em": "MeanTeacher + UNETR (microSAM-em)",
    "micromatch-sam": "MicroMatch (SAM)",
    "micromatch-microsam-lm": "MicroMatch (microSAM-lm)",
    "micromatch-microsam-em": "MicroMatch (microSAM-em)",
}

F1_SCORES_NUCLEI = {
    "UNet": 0.75,
    "UNETR (SAM)": 0.80,
    "UNETR (microSAM-lm)": 0.82,
    "UNETR (microSAM-em)": 0.83,
    "UNETR (SAM2)": 0.81,
    "UNETR (DINOv2)": 0.79,
    "UNETR (DINOv3)": 0.78,
    "FixMatch": 0.70,
    "MeanTeacher": 0.72,
    "FixMatch + UNETR (SAM)": 0.78,
    "FixMatch + UNETR (microSAM-lm)": 0.80,
    "FixMatch + UNETR (microSAM-em)": 0.81,
    "MeanTeacher + UNETR (SAM)": 0.79,
    "MeanTeacher + UNETR (microSAM-lm)": 0.81,
    "MeanTeacher + UNETR (microSAM-em)": 0.82,
    "MicroMatch (SAM)": 0.82,
    "MicroMatch (microSAM-lm)": 0.83,
    "MicroMatch (microSAM-em)": 0.84,
}

F1_SCORES_MITO = {
    "UNet": 0.75,
    "UNETR (SAM)": 0.80,
    "UNETR (microSAM-lm)": 0.82,
    "UNETR (microSAM-em)": 0.83,
    "UNETR (SAM2)": 0.81,
    "UNETR (DINOv2)": 0.79,
    "UNETR (DINOv3)": 0.78,
    "FixMatch": 0.70,
    "MeanTeacher": 0.72,
    "FixMatch + UNETR (SAM)": 0.78,
    "FixMatch + UNETR (microSAM-lm)": 0.80,
    "FixMatch + UNETR (microSAM-em)": 0.81,
    "MeanTeacher + UNETR (SAM)": 0.79,
    "MeanTeacher + UNETR (microSAM-lm)": 0.81,
    "MeanTeacher + UNETR (microSAM-em)": 0.82,
    "MicroMatch (SAM)": 0.82,
    "MicroMatch (microSAM-lm)": 0.83,
    "MicroMatch (microSAM-em)": 0.84,
}

F1_SCORES_NEURONS = {
    "UNet": 0.75,
    "UNETR (SAM)": 0.80,
    "UNETR (microSAM-lm)": 0.82,
    "UNETR (microSAM-em)": 0.83,
    "UNETR (SAM2)": 0.81,
    "UNETR (DINOv2)": 0.79,
    "UNETR (DINOv3)": 0.78,
    "FixMatch": 0.70,
    "MeanTeacher": 0.72,
    "FixMatch + UNETR (SAM)": 0.78,
    "FixMatch + UNETR (microSAM-lm)": 0.80,
    "FixMatch + UNETR (microSAM-em)": 0.81,
    "MeanTeacher + UNETR (SAM)": 0.79,
    "MeanTeacher + UNETR (microSAM-lm)": 0.81,
    "MeanTeacher + UNETR (microSAM-em)": 0.82,
    "MicroMatch (SAM)": 0.82,
    "MicroMatch (microSAM-lm)": 0.83,
    "MicroMatch (microSAM-em)": 0.84,
}


import os
import glob
import pandas as pd


def load_avg_metrics_from_folder(
    folder,
    model_name_to_display=None,
    file_suffix="_test_results.csv",
    avg_row_name="all-averaged",
):
    """
    Reads all files matching: <model-name><file_suffix> in `folder`.

    Returns
    -------
    metrics_by_method : dict
        metrics_by_method[display_name] = {
            "f1": float|None,
            "precision": float|None,
            "recall": float|None,
            "sbd": float|None,
            "pred_actual": str|None
        }

    Notes
    -----
    - model_name_to_display: dict mapping filename model keys -> display names
      e.g. {"unetr-sam": "UNETR (SAM)", ...}
      If None, the method key (from filename) is used as display name.
    - The averaged row is taken from dataset == avg_row_name if present,
      otherwise the last row.
    """
    if model_name_to_display is None:
        model_name_to_display = {}

    metrics_by_method = {}

    pattern = os.path.join(folder, f"*{file_suffix}")
    paths = sorted(glob.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"No files matching {pattern}")

    for path in paths:
        base = os.path.basename(path)
        if not base.endswith(file_suffix):
            continue

        model_key = base[: -len(file_suffix)]
        display_name = model_name_to_display.get(model_key, model_key)

        df = pd.read_csv(path)
        if "dataset" not in df.columns:
            raise ValueError(f"[{path}] Missing 'dataset' column. Found: {list(df.columns)}")

        avg_row = df[df["dataset"].astype(str) == avg_row_name]
        if len(avg_row) == 0:
            avg_row = df.tail(1)
        else:
            avg_row = avg_row.tail(1)

        def _get_float(col):
            if col not in df.columns:
                return None
            v = avg_row.iloc[0][col]
            if pd.isna(v) or v == "":
                return None
            return float(v)

        def _get_str(col):
            if col not in df.columns:
                return None
            v = avg_row.iloc[0][col]
            if pd.isna(v) or v == "":
                return None
            return str(v)

        metrics_by_method[display_name] = {
            "f1": _get_float("f1-score"),
            "precision": _get_float("precision"),
            "recall": _get_float("recall"),
            "sbd": _get_float("SBD score"),
            "pred_actual": _get_str("#pred / #actual"),
        }

    return metrics_by_method


def to_scores_dict(metrics_by_method, metric="f1"):
    """Convert metrics_by_method -> {display_name: scalar} for plotting."""
    return {method: d.get(metric, None) for method, d in metrics_by_method.items()}

if __name__ == "__main__":

    NAME_MAP = {**SUPERVISED, **SEMISUPERVISED}

    nuclei_folder = "/Users/marei/git-repositories/micro-match/experiments/3d_experiments/evaluation"
    metrics_nuclei = load_avg_metrics_from_folder(nuclei_folder, model_name_to_display=NAME_MAP)
    f1_nuclei = to_scores_dict(metrics_nuclei, metric="f1")

    # Now f1_nuclei is in the right shape for your plotting functions:
    # { "UNet": 0.75, "UNETR (SAM)": 0.80, ... }
    print(f1_nuclei)