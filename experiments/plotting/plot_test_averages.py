import os
import numpy as np
import matplotlib.pyplot as plt

from plot_util import (
    SUPERVISED,
    SEMISUPERVISED,
    F1_SCORES_NUCLEI,
    F1_SCORES_MITO,
    F1_SCORES_NEURONS,
    load_avg_metrics_from_folder,
    to_scores_dict,
)

plt.rcParams.update({
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
})


def _dedupe_preserve_order(seq):
    seen, out = set(), []
    for x in seq:
        if x in seen:
            continue
        seen.add(x)
        out.append(x)
    return out


def compute_method_avg_ranks(scores_by_dataset, methods_filter=None):
    ranks_per_method = {}
    for _, score_dict in scores_by_dataset.items():
        methods, scores = [], []
        for m, v in score_dict.items():
            if methods_filter is not None and m not in methods_filter:
                continue
            if v is None:
                continue
            methods.append(m)
            scores.append(float(v))
        if not methods:
            continue

        scores = np.asarray(scores, dtype=float)
        idx_sorted = np.argsort(-scores)  # descending
        for rank_pos, idx_m in enumerate(idx_sorted):
            m = methods[idx_m]
            ranks_per_method.setdefault(m, []).append(rank_pos + 1)

    avg_rank = {m: float(np.mean(r)) for m, r in ranks_per_method.items()}
    sorted_methods = sorted(avg_rank.keys(), key=lambda mm: avg_rank[mm])
    final_rank = {m: i + 1 for i, m in enumerate(sorted_methods)}
    return avg_rank, final_rank


def _barplot_one_panel(
    ax,
    methods,
    vals,
    disp_names,
    title,
    avg_rank_dict=None,
    highlight_method=None,
):
    color_top1 = "#1f77b4"
    color_top2 = "#6baed6"
    color_top3 = "#c6dbef"
    color_rest = "#d9d9d9"

    x = np.arange(len(methods))
    vals = np.asarray(vals, dtype=float)

    colors = [color_rest] * len(methods)
    if len(methods) > 0:
        sorted_idx = np.argsort(vals)[::-1]
        top_idx = sorted_idx[:3]
        if len(top_idx) > 0:
            colors[top_idx[0]] = color_top1
        if len(top_idx) > 1:
            colors[top_idx[1]] = color_top2
        if len(top_idx) > 2:
            colors[top_idx[2]] = color_top3

    ax.bar(x, vals, color=colors)

    highlight_indices = [i for i, m in enumerate(methods) if m == highlight_method]

    for i, v in enumerate(vals):
        y_text = min(v + 0.01, 0.98)
        m = methods[i]
        r = avg_rank_dict.get(m) if avg_rank_dict is not None else None
        label = f"{v:.3f}\n({r:.2f})" if r is not None else f"{v:.3f}"
        fw = "bold" if i in highlight_indices else "normal"
        ax.text(x[i], y_text, label, ha="center", va="bottom", fontsize=8, fontweight=fw)

    ax.set_xticks(x)
    ax.set_xticklabels(disp_names, rotation=45, ha="right")
    for idx_lbl, lbl in enumerate(ax.get_xticklabels()):
        if idx_lbl in highlight_indices:
            lbl.set_fontweight("bold")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title(title, fontweight="bold")
    ax.set_ylim(0.0, 1.0)


def plot_f1_three_datasets_split(
    scores_nuclei,
    scores_mito,
    scores_neurons,
    supervised_methods,
    semisupervised_methods,
    dataset_titles=("Nuclei", "Mitochondria", "Neurons"),
    ylabel="F1 score (test)",
    highlight_method=None,             # e.g. "MicroMatch (microSAM-em)"
    display_name_map=None,
    save_path="f1_three_datasets_split.png",
):
    supervised_methods = _dedupe_preserve_order(supervised_methods)
    semisupervised_methods = _dedupe_preserve_order(semisupervised_methods)

    if display_name_map is None:
        display_name_map = {}
    for m in supervised_methods + semisupervised_methods:
        display_name_map.setdefault(m, m)

    scores_by_dataset = {
        dataset_titles[0]: scores_nuclei,
        dataset_titles[1]: scores_mito,
        dataset_titles[2]: scores_neurons,
    }

    # Avg ranks across all datasets (computed separately for supervised and semi-supervised)
    avg_rank_sup, _ = compute_method_avg_ranks(scores_by_dataset, methods_filter=set(supervised_methods))
    avg_rank_semi, _ = compute_method_avg_ranks(scores_by_dataset, methods_filter=set(semisupervised_methods))

    fig, axes = plt.subplots(
        nrows=3, ncols=2,
        figsize=(12, 7.2),
        sharey=True,
    )

    for row_idx, (ds_name, score_dict) in enumerate(scores_by_dataset.items()):
        # left: supervised
        ax_sup = axes[row_idx, 0]
        methods_sup = [m for m in supervised_methods if m in score_dict and score_dict[m] is not None]
        vals_sup = [float(score_dict[m]) for m in methods_sup]
        disp_sup = [display_name_map[m] for m in methods_sup]
        _barplot_one_panel(
            ax_sup, methods_sup, vals_sup, disp_sup,
            title=f"{ds_name} — Supervised",
            avg_rank_dict=avg_rank_sup,
            highlight_method=highlight_method,
        )

        # right: semi-supervised
        ax_semi = axes[row_idx, 1]
        methods_semi = [m for m in semisupervised_methods if m in score_dict and score_dict[m] is not None]
        vals_semi = [float(score_dict[m]) for m in methods_semi]
        disp_semi = [display_name_map[m] for m in methods_semi]
        _barplot_one_panel(
            ax_semi, methods_semi, vals_semi, disp_semi,
            title=f"{ds_name} — Semi-supervised",
            avg_rank_dict=avg_rank_semi,
            highlight_method=highlight_method,
        )

    # shared y label (same pattern as your reference script)
    fig.text(
        0.04, 0.5, ylabel,
        va="center", ha="center",
        rotation="vertical",
        fontsize=11, fontweight="bold",
    )

    fig.tight_layout(rect=[0.06, 0.02, 1, 0.98])

    if save_path is not None:
        fig.savefig(save_path, bbox_inches="tight", dpi=300)
        root, _ = os.path.splitext(save_path)
        fig.savefig(root + ".svg", bbox_inches="tight")

    return fig, axes


# ---------------- Example usage ----------------
if __name__ == "__main__":
    # expects you already defined:
    #   SUPERVISED, SEMISUPERVISED, F1_SCORES (nuclei), F1_SCORES_MITO, F1_SCORES_NEURONS

    NAME_MAP = {**SUPERVISED, **SEMISUPERVISED}

    nuclei_folder = "/Users/marei/git-repositories/micro-match/experiments/3d_experiments/evaluation"
    metrics_nuclei = load_avg_metrics_from_folder(nuclei_folder, model_name_to_display=NAME_MAP)

    f1_scores_nuclei = to_scores_dict(F1_SCORES_NUCLEI, metric="f1")
    f1_scores_mito = to_scores_dict(F1_SCORES_MITO, metric="f1")
    f1_scores_neurons = to_scores_dict(F1_SCORES_NEURONS, metric="f1")

    plot_f1_three_datasets_split(
        scores_nuclei=f1_scores_nuclei,
        scores_mito=f1_scores_mito,
        scores_neurons=f1_scores_neurons,
        supervised_methods=SUPERVISED,
        semisupervised_methods=SEMISUPERVISED,
        highlight_method="MicroMatch (microSAM-em)",
        display_name_map=NAME_MAP,
        save_path="f1_three_datasets_split.png",
    )