import z5py
import numpy as np
import napari
from glob import glob
import os

def main():
    model_name = "mean-teacher-unetr-4"
    data_paths = glob(os.path.join(
        "/Users/marei/git-repositories/micro-match/experiments/cremi/model_benchmarking/evaluation/predictions/", model_name, "*.n5"
    ))

    for path in data_paths:
        print(f"Loading data from: {path}")
        f = z5py.File(path, 'r')
        raw = f['raw'][:]
        labels = f['labels'][:]
        pred = f['pred'][:]
        seg = f['seg'][:]

        v = napari.Viewer()
        v.add_image(raw, name='raw')
        v.add_image(labels, name='labels')
        v.add_image(pred[0], name='aff_z')
        v.add_image(pred[1], name='aff_y')
        v.add_image(pred[2], name='aff_x')
        v.add_labels(seg, name='seg')
        napari.run()


if __name__ == "__main__":
    main()