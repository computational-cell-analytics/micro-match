import z5py
import numpy as np
import napari
from glob import glob
import os

def main():
    data_paths = glob(os.path.join("/Users/marei/evaluation/predictions/", "unet-2d-from-scratch", "*.n5"))

    for path in data_paths:
        f = z5py.File(path, 'r')
        raw = f['raw'][:]
        labels = f['labels'][:]
        pred = f['pred'][:]
        seg = f['seg'][:]

        v = napari.Viewer()
        v.add_image(raw, name='raw')
        v.add_image(labels, name='labels')
        v.add_image(pred[0], name='pred-fore')
        v.add_image(pred[1], name='pred-cb')
        v.add_image(pred[2], name='pred-bd')
        v.add_labels(seg, name='seg')
        napari.run()


if __name__ == "__main__":
    main()