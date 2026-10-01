import napari
from glob import glob
import os
import h5py
from micro_match.util import open_file


def view_one_model(model_name):
    data_paths = glob(os.path.join(
        "/Users/marei/git-repositories/micro-match/experiments/igor/model_benchmarking/evaluation/predictions/",
        "**", "*.h5"
    ), recursive=True)

    f = h5py.File("/Users/marei/fruit-fly-data/igor-the-larva/segmentation/cell_segmentation/train_data/supervised/test/data_block_2.h5", 'r')
    print(list(f.keys()))
    raw = f['raw'][:]
    labels = f['labels/cells'][:]

    for path in data_paths:
        print(f"Loading data from: {path}")
        f = open_file(path)
        print(list(f.keys()))
        # raw = f['raw'][:]
        # labels = f['labels/cells'][:]
        pred = f["pred"][:]
        seg = f["seg"][:]
        seg_nuclei = f["seg_nuclei"][:]

        v = napari.Viewer()
        v.add_image(raw, name='raw')
        v.add_image(labels, name='labels')
        v.add_image(pred, name='pred')
        v.add_labels(seg, name='seg')
        v.add_labels(seg_nuclei, name='seg_nuclei')
        napari.run()


if __name__ == "__main__":
    model_name = None
    view_one_model(model_name)
