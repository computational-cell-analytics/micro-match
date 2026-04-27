import z5py
import h5py
import napari
from glob import glob
import os


def main():

    with z5py.File("/Users/marei/git-repositories/micro-match/experiments/mito_em/mossy/train_data/supervised/train/me2-mossy_train02_sup.n5", "r") as f:
        raw = f["raw"][:]
        labels = f["labels"][:]
        # seg = f["seg"][:]

    # with h5py.File("/Users/marei/me2-macro_test01_empanada.h5", "r") as f_out:
    #     print(list(f_out.keys()))
    #     seg = f_out["seg"][:]

    v = napari.Viewer()
    v.add_image(raw, name='raw')
    v.add_labels(labels, name='labels')
    # v.add_labels(seg, name='segmentation')
    napari.run()


if __name__ == "__main__":
    main()