from torch_em.data import datasets


def download_data():
    datasets.mitoem.get_mitoem_data(
        path="/mnt/lustre-rzg/workspaces/ws/nim00020/u19382-micromatch-data/mito_em",
        samples=["human", "rat"],
        splits=["train", "val"],
        download=True,
    )


if __name__ == "__main__":
    download_data()
