import napari
from glob import glob
import os
from micro_match.util import open_file


def view_one_model(model_name):
    data_paths = glob(os.path.join(
        "/Users/marei/git-repositories/micro-match/experiments/seymour/domain_adaptation/platy/train/", "*.h5"
    ))

    for path in data_paths:
        print(f"Loading data from: {path}")
        f = open_file(path)
        raw = f['volumes/raw'][:]
        labels = f['volumes/labels/nucleus_instance_labels'][:]
        pred = f["pred"][:]

        v = napari.Viewer()
        v.add_image(raw, name='raw')
        v.add_image(labels, name='labels')
        v.add_image(pred, name='pred')
        napari.run()


if __name__ == "__main__":
    model_name = "sam-supervised"
    view_one_model(model_name)
