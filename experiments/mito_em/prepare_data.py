import z5py
from micro_match.util import open_file


def train_val_split(input_dir, samples):
    for sample in samples:
        f = open_file(f"{input_dir}/{sample}_train.n5")
        raw = f["raw"]
        labels = f["labels"]

        print("Data shape:", raw.shape)

        z_split = 64

        # cut off validation data from train block
        # save all for unsupervised validation
        with z5py.File(f"{input_dir}/train_data/unsupervised/val/{sample}_val.n5", "w") as f_out:
            f_out.create_dataset("raw", data=raw[:z_split, :, :], compression="gzip")

        # save small block for supervised validation
        with z5py.File(f"{input_dir}/train_data/supervised/val/{sample}_val.n5", "w") as f_out:
            f_out.create_dataset("raw", data=raw[:z_split, :512, :512], compression="gzip")
            f_out.create_dataset("labels", data=labels[:z_split, :512, :512], compression="gzip")

        # save train data
        # save all for unsupervised training
        with z5py.File(f"{input_dir}/train_data/unsupervised/train/{sample}_train.n5", "w") as f_out:
            f_out.create_dataset("raw", data=raw[z_split:, :, :], compression="gzip")

        # save 4 blocks with labels for supervised training
        x_start = 0
        y_start = 0

        for i in range(1, 5):

            print("Start values:", x_start, y_start, z_split)

            with z5py.File(f"{input_dir}/train_data/supervised/train/{sample}_train_{i}.n5", "w") as f_out:
                f_out.create_dataset(
                    "raw",
                    data=raw[
                        z_split:z_split + 64,
                        y_start:y_start + 512,
                        x_start:x_start + 512,
                    ],
                    compression="gzip",
                )
                f_out.create_dataset(
                    "labels",
                    data=labels[
                        z_split:z_split + 64,
                        y_start:y_start + 512,
                        x_start:x_start + 512,
                    ],
                    compression="gzip",
                )
            x_start += 512
            y_start += 512


if __name__ == "__main__":

    input_dir = "/mnt/lustre-rzg/workspaces/ws/nim00020/u19382-micromatch-data/mito_em"
    samples = ["human", "rat"]
    train_val_split(input_dir, samples)
