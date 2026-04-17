import z5py
import h5py
import numpy as np
import napari
from glob import glob
import os
from skimage.segmentation import find_boundaries


def view_one_model(model_name):
    data_paths = glob(os.path.join(
        "/Users/marei/git-repositories/micro-match/experiments/seymour/domain_adaptation/platy/train/", "*.h5"
    ))

    for path in data_paths:
        print(f"Loading data from: {path}")
        file_name = os.path.basename(path).split(".")[0]
        f = h5py.File(path, 'r')
        raw = f['volumes/raw'][:]
        labels = f['volumes/labels/nucleus_instance_labels'][:]
        
        # load predictions and segmentations for all models in the same folder
        # with h5py.File(f"/Users/marei/git-repositories/micro-match/experiments/seymour/domain_adaptation/igor/evaluation/predictions/{model_name}/{file_name}.h5", 'r') as f_pred:
        #     pred = f_pred['pred'][:]
        #     seg = f_pred['seg'][:]

        v = napari.Viewer()
        v.add_image(raw, name='raw')
        v.add_image(labels, name='labels')
        # v.add_image(pred[0], name='foreground')
        # v.add_image(pred[1], name='boundary')
        # v.add_labels(seg, name='seg')
        napari.run()


if __name__ == "__main__":
    model_name = "sam-supervised"
    view_one_model(model_name)

# "unimatch-sam-semisupervised" alles ein instance