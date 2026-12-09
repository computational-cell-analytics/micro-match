import z5py
import numpy as np
from micro_match.util import open_file


def filter_labels(labels, min_size=3000):
    counts = np.bincount(labels.ravel())
    small_labels = np.where(counts < min_size)[0]
    small_labels = small_labels[small_labels != 0]

    labels[np.isin(labels, small_labels)] = 0

    return labels


def train_val_split(input_dir, samples):
    for sample in samples:
        with open_file(f"{input_dir}/{sample}_train.n5") as f:
            raw = f["raw"]
            labels = f["labels"]

            z_split = 64

            # ---- VAL ----
            raw_val = raw[:z_split]
            labels_val = labels[:z_split]

            labels_val_filtered = filter_labels(labels_val)

            print("save validation data")
            with z5py.File(
                f"{input_dir}/train_data/domain_adaptation/supervised/val/{sample}_val.n5",
                "w",
            ) as f_out:
                f_out.create_dataset("raw", data=raw_val, compression="gzip")
                f_out.create_dataset("labels", data=labels_val_filtered, compression="gzip")

            del raw_val, labels_val, labels_val_filtered  # free memory

            # ---- TRAIN ----
            raw_train = raw[z_split:]
            labels_train = labels[z_split:]

            labels_train_filtered = filter_labels(labels_train)

            print("save training data")
            with z5py.File(
                f"{input_dir}/train_data/domain_adaptation/supervised/train/{sample}_train.n5",
                "w",
            ) as f_out:
                f_out.create_dataset("raw", data=raw_train, compression="gzip")
                f_out.create_dataset("labels", data=labels_train_filtered, compression="gzip")

            del raw_train, labels_train, labels_train_filtered


if __name__ == "__main__":

    input_dir = "/mnt/lustre-rzg/workspaces/ws/nim00020/u19382-micromatch-data/mito_em"
    samples = ["human", "rat"]
    train_val_split(input_dir, samples)
