import z5py
import napari
from glob import glob
import os


def main():
    input_dir = "/Users/marei/git-repositories/micro-match/experiments/mito_em/supervised"

    splits = ["train", "val", "test"]

    for split in splits:

        data_paths = glob(f"{input_dir}/{split}/*.n5")

        for path in data_paths:
            print(f"Loading data from: {path}")
            f = z5py.File(path, 'r')
            raw = f['raw'][:]
            labels = f['labels'][:]

            v = napari.Viewer()
            v.add_image(raw, name='raw')
            v.add_image(labels, name='labels')
            napari.run()


if __name__ == "__main__":
    main()