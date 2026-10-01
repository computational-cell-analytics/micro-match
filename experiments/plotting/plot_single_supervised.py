import os
import matplotlib.pyplot as plt

from plot_supervised import _barplot_one_panel
from plot_util import load_metric_from_folder


def plot_testset_average(
    metric_dict,
    dataset,
    metric,
    save_path=None,
):

    fig, ax = plt.subplots(nrows=1, ncols=1, figsize=(4, 4))

    _barplot_one_panel(
        ax,
        metric_dict,
        dataset_name=dataset,
        metric=metric,
    )

    fig.tight_layout()
    plt.show()

    if save_path is not None:
        fig.savefig(save_path, bbox_inches="tight", dpi=300)
        root, _ = os.path.splitext(save_path)
        fig.savefig(root + ".svg", bbox_inches="tight")


# ---------------- Example usage ----------------
if __name__ == "__main__":

    dataset = "igor"
    metric = "msa"

    print(f"Loading {metric} for {dataset}...")
    input_dir = f"/Users/marei/git-repositories/micro-match/experiments/{dataset}/model_benchmarking/evaluation/"
    metric_dict = load_metric_from_folder(input_dir, metric=metric)

    print(len(metric_dict), "models found in metric dict.")
    print(metric_dict)

    plot_testset_average(
        metric_dict,
        dataset=dataset,
        metric=metric,
        save_path=f"plots/test_averages_supervised_{dataset}.pdf",
    )
