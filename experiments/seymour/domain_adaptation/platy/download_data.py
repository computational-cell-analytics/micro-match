from torch_em.data import datasets


def download_data():
    datasets.platynereis.get_platynereis_data(
        path="/mnt/lustre-rzg/workspaces/ws/nim00020/u19382-micromatch-data/nuclei_data/platy",
        name="nuclei",
        download=True,
    )


if __name__ == "__main__":
    download_data()
