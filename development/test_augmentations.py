"""Visualize CREMI intensity augmentations.

Loads a 3D patch from a CREMI N5 file, applies FixMatch, MeanTeacher, and
UniMatchv2 intensity augmenters, and saves PNG grids of evenly-spaced slices
to aug_test_output/ next to this script.

Usage:
    cd experiments/cremi
    python test_augmentations.py [--data_path PATH] [--n_slices N]
"""

import argparse
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch
import z5py

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

from micro_match.intensity_augmenters import (
    get_fixmatch_intensity_augmenters,
    get_mean_teacher_intensity_augmenters,
    get_unimatchv2_intensity_augmenters,
)

DEFAULT_DATA_PATH = (
    "/mnt/lustre-rzg/workspaces/ws/nim00020/u19382-micromatch-data"
    "/cremi/train_data/unsupervised/train/cremi_B_1.n5"
)
RAW_KEY = "raw"
PATCH_SHAPE = (8, 256, 256)
NDIM = 3
P = 0.75
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "aug_test_output")


def load_patch(path, key, patch_shape):
    with z5py.File(path, "r") as f:
        ds = f[key]
        starts = [(s - p) // 2 for s, p in zip(ds.shape, patch_shape)]
        slices = tuple(slice(s, s + p) for s, p in zip(starts, patch_shape))
        raw = ds[slices].astype(np.float32)
    raw = (raw - raw.min()) / (raw.max() - raw.min() + 1e-8)
    return raw


def to_tensor(raw):
    # (D, H, W) -> (1, 1, D, H, W)
    return torch.from_numpy(raw)[None, None]


def apply_augmenter(augmenter, tensor):
    with torch.no_grad():
        out = augmenter.transform(tensor)
    return out[0, 0].numpy()


def save_grid(columns, title, output_path, n_slices):
    """Save a grid of slices.

    columns: list of (label, array) where array has shape (D, H, W)
    """
    d = columns[0][1].shape[0]
    indices = np.linspace(0, d - 1, min(n_slices, d), dtype=int)
    n_rows = len(indices)
    n_cols = len(columns)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3 * n_cols, 3 * n_rows), squeeze=False)

    for col, (label, arr) in enumerate(columns):
        axes[0, col].set_title(label, fontsize=10)
        for row, idx in enumerate(indices):
            ax = axes[row, col]
            ax.imshow(arr[idx], cmap="gray", vmin=0, vmax=1)
            ax.axis("off")
            if col == 0:
                ax.set_ylabel(f"z={idx}", fontsize=8)

    fig.suptitle(title, fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", default=DEFAULT_DATA_PATH)
    parser.add_argument("--n_slices", type=int, default=4, help="Number of slices to show per augmenter")
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print(f"Loading patch from {args.data_path} ...")
    raw = load_patch(args.data_path, RAW_KEY, PATCH_SHAPE)
    print(f"  shape={raw.shape}, range=[{raw.min():.3f}, {raw.max():.3f}]")

    tensor = to_tensor(raw)

    print("Applying FixMatch augmenters ...")
    fm = get_fixmatch_intensity_augmenters(ndim=NDIM, p=P)
    save_grid(
        [
            ("original", raw),
            ("teacher (weak)", apply_augmenter(fm.teacher, tensor.clone())),
            ("student (strong)", apply_augmenter(fm.student, tensor.clone())),
        ],
        title="FixMatch intensity augmentations (CREMI 3D)",
        output_path=os.path.join(OUTPUT_DIR, "fixmatch.png"),
        n_slices=args.n_slices,
    )

    print("Applying MeanTeacher augmenters ...")
    mt = get_mean_teacher_intensity_augmenters(ndim=NDIM, p=P)
    save_grid(
        [
            ("original", raw),
            ("teacher (weak)", apply_augmenter(mt.teacher, tensor.clone())),
            ("student (weak)", apply_augmenter(mt.student, tensor.clone())),
        ],
        title="MeanTeacher intensity augmentations (CREMI 3D)",
        output_path=os.path.join(OUTPUT_DIR, "mean_teacher.png"),
        n_slices=args.n_slices,
    )

    print("Applying UniMatchv2 augmenters ...")
    um = get_unimatchv2_intensity_augmenters(ndim=NDIM, p=P)
    save_grid(
        [
            ("original", raw),
            ("weak", apply_augmenter(um.weak, tensor.clone())),
            ("strong1", apply_augmenter(um.strong1, tensor.clone())),
            ("strong2", apply_augmenter(um.strong2, tensor.clone())),
        ],
        title="UniMatchv2 intensity augmentations (CREMI 3D)",
        output_path=os.path.join(OUTPUT_DIR, "unimatchv2.png"),
        n_slices=args.n_slices,
    )

    print(f"\nDone. PNGs saved to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
