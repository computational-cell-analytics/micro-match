from torch_em.data import datasets


def download_data():
    splits = ["train", "test", "val"]
    for split in splits:
        datasets.microns_nuclei.get_microns_nuclei_data(
            path="/mnt/lustre-rzg/workspaces/ws/nim00020/u19382-micromatch-data/nuclei_data/microns/supervised",
            split=split,
            download=True,
        )


if __name__ == "__main__":
    download_data()
