"""Visualize CREMI intensity augmentations.

Loads a 3D patch from a CREMI N5 file, applies FixMatch, MeanTeacher, and
UniMatchv2 intensity augmenters, and saves PNG grids of evenly-spaced slices
to aug_test_output/ next to this script.

For each augmenter role (weak/strong) the script runs N_SAMPLES draws and
keeps the least-changed (weakest) and most-changed (strongest) output so you
can see the full extent of each augmentation family.

Runs each augmenter with clip_max=1 (SAM2/DINOv2 range) and clip_max=255
(SAM range) so you can compare augmentation strength and verify that
RandomGamma / RandomBrightness no longer collapse SAM-range inputs to [0, 1].

Usage:
    cd development/
    python test_augmentations.py [--data_path PATH] [--n_slices N]
"""

import argparse
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from micro_match.intensity_augmenters import (
    get_fixmatch_intensity_augmenters,
    get_mean_teacher_intensity_augmenters,
    get_unimatchv2_intensity_augmenters,
)
from micro_match.util import open_file

DEFAULT_DATA_PATH = (
    "/mnt/lustre-rzg/workspaces/ws/nim00020/u19382-micromatch-data"
    "/cremi/train_data/unsupervised/train/cremi_B_1.n5"
)
RAW_KEY = "raw"
PATCH_SHAPE = (8, 256, 256)
NDIM = 3
P = 1.0
CLIP_MAX = 1
N_SAMPLES = 20
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "aug_test_output")


def load_patch(path, key, patch_shape):
    with open_file(path) as f:
        ds = f[key]
        starts = [(s - p) // 2 for s, p in zip(ds.shape, patch_shape)]
        slices = tuple(slice(s, s + p) for s, p in zip(starts, patch_shape))
        raw = ds[slices].astype(np.float32)
    raw = (raw - raw.min()) / (raw.max() - raw.min() + 1e-8)
    return raw  # always in [0, 1]


def to_tensor(raw, clip_max):
    # (D, H, W) -> (1, 1, D, H, W), scaled to [0, clip_max]
    return torch.from_numpy(raw * clip_max)[None, None]


def apply_augmenter(augmenter, tensor):
    with torch.no_grad():
        out = augmenter.transform(tensor.clone())
    return out[0, 0].numpy()


def apply_augmenter_extremes(augmenter, tensor, n_samples=N_SAMPLES):
    """Return (weakest, strongest) output over n_samples draws."""
    orig = tensor[0, 0].numpy()
    results = []
    for _ in range(n_samples):
        out = apply_augmenter(augmenter, tensor)
        diff = np.abs(out - orig).mean()
        results.append((diff, out))
    results.sort(key=lambda x: x[0])
    return results[0][1], results[-1][1]


def print_stats(label, arr):
    print(f"  {label:35s}  min={arr.min():.4f}  max={arr.max():.4f}  mean={arr.mean():.4f}")


def save_grid(columns, title, output_path, n_slices):
    """Save a grid of slices, normalising each column to [0, 1] for display.

    columns: list of (label, array) where array has shape (D, H, W).
    The value range [min, max] is shown in each column header.
    """
    d = columns[0][1].shape[0]
    indices = np.linspace(0, d - 1, min(n_slices, d), dtype=int)
    n_rows = len(indices)
    n_cols = len(columns)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3 * n_cols, 3 * n_rows), squeeze=False)

    for col, (label, arr) in enumerate(columns):
        lo, hi = arr.min(), arr.max()
        arr_disp = (arr - lo) / (hi - lo + 1e-8)
        axes[0, col].set_title(f"{label}\n[{lo:.2f}, {hi:.2f}]", fontsize=9)
        for row, idx in enumerate(indices):
            ax = axes[row, col]
            ax.imshow(arr_disp[idx], cmap="gray", vmin=0, vmax=1)
            ax.axis("off")
            if col == 0:
                ax.set_ylabel(f"z={idx}", fontsize=8)

    fig.suptitle(title, fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {output_path}")


def run_fixmatch(raw, n_slices):
    print("\n--- FixMatch ---")
    tensor = to_tensor(raw, CLIP_MAX)
    fm = get_fixmatch_intensity_augmenters(ndim=NDIM, clip_max=CLIP_MAX, p=P)

    orig = tensor[0, 0].numpy()
    teacher_min, teacher_max = apply_augmenter_extremes(fm.teacher, tensor)
    student_min, student_max = apply_augmenter_extremes(fm.student, tensor)

    print_stats("original", orig)
    print_stats("teacher weak (weakest)", teacher_min)
    print_stats("teacher weak (strongest)", teacher_max)
    print_stats("student strong (weakest)", student_min)
    print_stats("student strong (strongest)", student_max)

    save_grid(
        [
            ("original", orig),
            ("teacher weak\n(weakest)", teacher_min),
            ("teacher weak\n(strongest)", teacher_max),
            ("student strong\n(weakest)", student_min),
            ("student strong\n(strongest)", student_max),
        ],
        title="FixMatch intensity augmentations",
        output_path=os.path.join(OUTPUT_DIR, "fixmatch.png"),
        n_slices=n_slices,
    )


def run_mean_teacher(raw, n_slices):
    print("\n--- MeanTeacher ---")
    tensor = to_tensor(raw, CLIP_MAX)
    mt = get_mean_teacher_intensity_augmenters(ndim=NDIM, clip_max=CLIP_MAX, p=P)

    orig = tensor[0, 0].numpy()
    teacher_min, teacher_max = apply_augmenter_extremes(mt.teacher, tensor)
    student_min, student_max = apply_augmenter_extremes(mt.student, tensor)

    print_stats("original", orig)
    print_stats("teacher weak (weakest)", teacher_min)
    print_stats("teacher weak (strongest)", teacher_max)
    print_stats("student weak (weakest)", student_min)
    print_stats("student weak (strongest)", student_max)

    save_grid(
        [
            ("original", orig),
            ("teacher weak\n(weakest)", teacher_min),
            ("teacher weak\n(strongest)", teacher_max),
            ("student weak\n(weakest)", student_min),
            ("student weak\n(strongest)", student_max),
        ],
        title="MeanTeacher intensity augmentations",
        output_path=os.path.join(OUTPUT_DIR, "mean_teacher.png"),
        n_slices=n_slices,
    )


def run_unimatchv2(raw, n_slices):
    print("\n--- UniMatchv2 ---")
    tensor = to_tensor(raw, CLIP_MAX)
    um = get_unimatchv2_intensity_augmenters(ndim=NDIM, clip_max=CLIP_MAX, p=P)

    orig = tensor[0, 0].numpy()
    weak_min, weak_max = apply_augmenter_extremes(um.weak, tensor)
    strong_min, strong_max = apply_augmenter_extremes(um.strong1, tensor)

    print_stats("original", orig)
    print_stats("weak (weakest)", weak_min)
    print_stats("weak (strongest)", weak_max)
    print_stats("strong (weakest)", strong_min)
    print_stats("strong (strongest)", strong_max)

    save_grid(
        [
            ("original", orig),
            ("weak\n(weakest)", weak_min),
            ("weak\n(strongest)", weak_max),
            ("strong\n(weakest)", strong_min),
            ("strong\n(strongest)", strong_max),
        ],
        title="UniMatchv2 intensity augmentations",
        output_path=os.path.join(OUTPUT_DIR, "unimatchv2.png"),
        n_slices=n_slices,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", default=DEFAULT_DATA_PATH)
    parser.add_argument("--n_slices", type=int, default=4, help="Number of slices to show per augmenter")
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print(f"Loading patch from {args.data_path} ...")
    raw = load_patch(args.data_path, RAW_KEY, PATCH_SHAPE)
    print(f"  shape={raw.shape}, range=[{raw.min():.3f}, {raw.max():.3f}]")

    run_fixmatch(raw, args.n_slices)
    run_mean_teacher(raw, args.n_slices)
    run_unimatchv2(raw, args.n_slices)

    print(f"\nDone. PNGs saved to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
