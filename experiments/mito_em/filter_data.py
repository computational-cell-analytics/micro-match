import z5py
from glob import glob
import numpy as np
from micro_match.util import open_file, get_paths


def filter_ground_truth(input_dir, min_size=3000):
    data_paths = glob(f"{input_dir}/*.n5")

    for path in data_paths:
        print(path)

        with open_file(path) as f:
            labels = f["labels"][:]

        labels_filtered = labels.copy()

        # Count voxels per label
        counts = np.bincount(labels.ravel())

        # Find labels smaller than min_size (ignore background 0)
        small_labels = np.where(counts < min_size)[0]
        small_labels = small_labels[small_labels != 0]

        # Remove small objects
        labels_filtered[np.isin(labels, small_labels)] = 0
        print(f"Unique labels before filtering: {len(np.unique(labels))}")
        print(f"Unique labels after filtering: {len(np.unique(labels_filtered))}")

        with z5py.File(path, "a") as f:
            del f["labels"]
            del f["labels_filtered"]
            f.create_dataset("labels", data=labels_filtered, compression="gzip")


def replace_labels(output_dir, split):
    data_paths = get_paths(output_dir, split)

    for path in data_paths:
        print(f"Processing {path}")

        ds_name = path.split("/")[-1].split(".n5")[0]
        print(f"Dataset name: {ds_name}")

        # find filtered labels
        input_dir = "/mnt/lustre-rzg/workspaces/ws/nim00020/u19382-micromatch-data/mito_em/train_data/supervised_4blocks"
        print(f"Looking for labels in {input_dir}/{split}/{ds_name}.n5")
        with open_file(f"{input_dir}/{split}/{ds_name}.n5") as f:
            labels_filtered = f["labels"][:]

        with z5py.File(path, "a") as f_out:
            del f_out["labels"]
            f_out.create_dataset("labels", data=labels_filtered, compression="gzip")


if __name__ == "__main__":
    # input_dir = "/mnt/lustre-rzg/workspaces/ws/nim00020/u19382-micromatch-data/mito_em/train_data/supervised_4blocks"
    # splits = ["train", "val", "test"]

    # for split in splits:
    #     filter_ground_truth(input_dir=f"{input_dir}/{split}")

    output_dir = "/mnt/lustre-rzg/workspaces/ws/nim00020/u19382-micromatch-data/mito_em/train_data"
    data_scaling = ["supervised", "supervised_2blocks", "supervised_3blocks"]
    splits = ["train", "val", "test"]

    for scaling in data_scaling:
        for split in splits:
            replace_labels(output_dir=f"{output_dir}/{scaling}", split=split)
