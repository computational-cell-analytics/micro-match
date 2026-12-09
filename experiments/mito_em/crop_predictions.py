"""Crop the mito_em segmentations to [:64, :512, :512] so they can be downloaded quickly."""
import os
from glob import glob

import h5py

ROOT = "/mnt/lustre-rzg/workspaces/ws/nim00020/u19382-micromatch-midl/mito_em/model_benchmarking/evaluation"
INPUT_DIR = os.path.join(ROOT, "predictions")
OUTPUT_DIR = os.path.join(ROOT, "predictions_cropped")
Z, Y, X = 64, 512, 512


def main():
    for in_path in sorted(glob(os.path.join(INPUT_DIR, "*", "*.h5"))):
        model = os.path.basename(os.path.dirname(in_path))
        out_path = os.path.join(OUTPUT_DIR, model, os.path.basename(in_path))
        if os.path.exists(out_path):
            continue

        with h5py.File(in_path, "r") as f:
            seg = f["seg"][:Z, :Y, :X]

        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with h5py.File(out_path, "w") as f:
            f.create_dataset("seg", data=seg, compression="gzip")
        print(f"{out_path}: {seg.shape}")


if __name__ == "__main__":
    main()
