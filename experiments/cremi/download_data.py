from torch_em.data import datasets


def download_data():
    datasets.cremi.get_cremi_data(
        path="/mnt/lustre-rzg/workspaces/ws/nim00020/u19382-micromatch-data/cremi",
        samples=["A", "B", "C"],
        download=True,
    )


if __name__ == "__main__":
    download_data()
