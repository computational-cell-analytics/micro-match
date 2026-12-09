from glob import glob
import numpy as np
import pandas as pd
import skimage
from micro_match.util import open_file


def main():
    data_paths = glob("/mnt/lustre-rzg/workspaces/ws/nim00020/u19382-micromatch-data/mito_em/*.n5")

    mito_sizes = []

    for path in data_paths:
        print(path)
        f = open_file(path)
        labels = f["labels"]

        regionprops = skimage.measure.regionprops(labels[:])
        areas = [prop.area for prop in regionprops]

        mito_sizes.extend(areas)

        del labels, regionprops, areas

    # Save individual sizes
    mito_sizes_df = pd.DataFrame(mito_sizes, columns=["size"])
    mito_sizes_df.to_csv("./mito_sizes.csv", index=False)

    # Compute summary statistics
    mean_val = np.mean(mito_sizes)
    std_val = np.std(mito_sizes)
    min_val = np.min(mito_sizes)
    max_val = np.max(mito_sizes)

    # Save summary statistics
    summary_df = pd.DataFrame(
        [[mean_val, std_val, min_val, max_val]],
        columns=["mean", "std", "min", "max"]
    )

    summary_df.to_csv("./mito_sizes_summary.csv", index=False)


if __name__ == "__main__":
    main()
