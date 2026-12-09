import os
from glob import glob

import napari
from micro_match.util import open_file

PRED_DIR = "/Users/marei/git-repositories/micro-match/experiments/igor/model_benchmarking/evaluation/predictions/"
DATA_DIR = "/Users/marei/fruit-fly-data/igor-the-larva/segmentation/cell_segmentation/train_data/supervised/test/"
TEST_IDS = [5, 7]


def view_all_models(block_id):
    """Open one napari viewer with raw, labels and the predictions of all models for one test block."""
    with open_file(os.path.join(DATA_DIR, f"data_block_{block_id}.h5"), "r") as f:
        raw = f["raw"][:]
        labels = f["labels/cells"][:]

    v = napari.Viewer(title=f"data_block_{block_id}")
    v.add_image(raw, name="raw")
    v.add_labels(labels, name="labels")

    pred_paths = sorted(glob(os.path.join(PRED_DIR, "*", "test", f"data_block_{block_id}.h5")))
    for path in pred_paths:
        model_name = path.split(os.sep)[-3]
        print(f"Loading {model_name} from: {path}")
        with open_file(path, "r") as f:
            v.add_image(f["pred"][:], name=f"{model_name}-pred", visible=False)
            v.add_labels(f["seg"][:], name=f"{model_name}-seg", visible=False)
            if "seg_nuclei" in f:
                v.add_labels(f["seg_nuclei"][:], name=f"{model_name}-seg_nuclei", visible=False)

    napari.run()


if __name__ == "__main__":
    for block_id in TEST_IDS:
        view_all_models(block_id)
