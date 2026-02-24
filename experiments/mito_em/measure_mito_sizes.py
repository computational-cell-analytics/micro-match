import z5py
from glob import glob
import pandas as pd
import skimage


def main():
    data_paths = glob("/mnt/lustre-rzg/workspaces/ws/nim00020/u19382-micromatch/mito_em/train_data/supervised_4blocks/train/*.n5")

    mito_sizes = []

    for path in data_paths:
        print(path)
        f = z5py.File(path, "r")
        labels = f["labels"]

        regionprops = skimage.measure.regionprops(labels[:])
        areas = [prop.area for prop in regionprops]

        mito_sizes.extend(areas)

    # save sizes as csv
    mito_sizes_df = pd.DataFrame(mito_sizes, columns=["size"])
    mito_sizes_df.to_csv("./mito_sizes.csv", index=False)


if __name__ == "__main__":
    main()
