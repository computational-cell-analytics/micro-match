import z5py
from micro_match.util import open_file


def main(input_dir, samples):

    for sample in samples:
        f = open_file(f"{input_dir}/train_data/supervised/train/all_blocks/cremi_{sample}_27_train_rest.n5")
        raw = f["raw"]
        neurons = f["labels/neurons"]
        clefts = f["labels/clefts"]

        print("Raw shape:", raw.shape)
        print("Neurons shape:", neurons.shape)
        print("Clefts shape:", clefts.shape)
        # (64, 1250, 738)

        with z5py.File(
            f"{input_dir}/train_data/supervised/train/all_blocks/cremi_{sample}_27_train_2.n5", "w"
        ) as f_out:
            f_out.create_dataset("raw", data=raw[:, :512, :512], compression="gzip")
            f_out.create_dataset("labels/neurons", data=neurons[:, :512, :512], compression="gzip")
            f_out.create_dataset("labels/clefts", data=clefts[:, :512, :512], compression="gzip")

        with z5py.File(
            f"{input_dir}/train_data/supervised/train/all_blocks/cremi_{sample}_27_train_3.n5", "w"
        ) as f_out:
            f_out.create_dataset("raw", data=raw[:, 512:1024, :512], compression="gzip")
            f_out.create_dataset("labels/neurons", data=neurons[:, 512:1024, :512], compression="gzip")
            f_out.create_dataset("labels/clefts", data=clefts[:, 512:1024, :512], compression="gzip")


if __name__ == "__main__":
    input_dir = "/mnt/lustre-rzg/workspaces/ws/nim00020/u19382-micromatch-data/cremi"
    main(input_dir, samples=["A", "B", "C"])
