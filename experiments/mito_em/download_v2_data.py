from torch_em.data import datasets

DATASETS = {
    "beta": "Dataset001_ME2-Beta",
    "jurkat": "Dataset002_ME2-Jurkat",
    "macro": "Dataset003_ME2-Macro",
    "mossy": "Dataset004_ME2-Mossy",
    "podo": "Dataset005_ME2-Podo",
    "pyra": "Dataset006_ME2-Pyra",  # not completed
    "sperm": "Dataset007_ME2-Sperm",
    "stem": "Dataset008_ME2-Stem",
}

DATASET_NAMES = list(DATASETS.keys())
DATASET_NAMES = ["pyra"]


def download_data():

    for dataset in DATASET_NAMES:
        print("Downloading dataset:", dataset)
        datasets.mitoemv2.get_mitoemv2_data(
            path="/mnt/lustre-rzg/workspaces/ws/nim00020/u19382-micromatch/mito_emv2",
            dataset=dataset,
            download=True,
        )


if __name__ == "__main__":
    download_data()
