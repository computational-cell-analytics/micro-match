import z5py
import torch_em
from glob import glob
from torch_em.model import UNet2d
import torch
from torch_em.util.prediction import predict_with_halo
import numpy as np
from torch_em.transform.raw import standardize
import napari


def main():

    model = "mean-teacher-unetr-test"

    data_paths = glob(f"/Users/marei/git-repositories/micro-match/experiments/3d_experiments/evaluation/predictions/{model}/*.n5")

    for path in data_paths:
        print(f"Processing {path}")
        f = z5py.File(path, 'r')
        raw = f["raw"][:]
        labels = f["labels"][:]
        pred = f["pred"][:]
        seg = f["seg"][:].astype(np.uint32)

        v = napari.Viewer()
        v.add_image(raw, name="raw")
        v.add_labels(labels, name="labels")
        v.add_image(pred, name="pred")
        v.add_labels(seg, name="seg")
        napari.run()


if __name__ == "__main__":
    main()