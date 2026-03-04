from typing import Any, Dict
import z5py
import h5py
import numpy as np
import pandas as pd
import configargparse
import os
from glob import glob

from elf.evaluation import matching, mean_segmentation_accuracy
from elf.parallel import size_filter


def evaluate_block(
    seg: np.ndarray,
    labels: np.ndarray,
    thresholds: np.ndarray = np.arange(0.5, 1.0, 0.05),
) -> Dict[str, Any]:
    """
    Compute all required statistics for a *single* segmentation block.
    """
    if seg.shape != labels.shape:
        raise ValueError("segmentation and labels must have the same shape")

    msa, accuracies = mean_segmentation_accuracy(
        segmentation=seg,
        groundtruth=labels,
        thresholds=thresholds,
        return_accuracies=True,
    )

    stats = matching(segmentation=seg, groundtruth=labels, threshold=0.5, criterion="iou", ignore_label=0)
    stats = {k: float(v) for k, v in stats.items()}

    pred_count = len(set(seg.flatten())) - (1 if 0 in seg else 0)
    actual_count = len(set(labels.flatten())) - (1 if 0 in labels else 0)

    out = {}
    out["f1"] = stats["f1"]
    out["precision"] = stats["precision"]
    out["recall"] = stats["recall"]
    for i, thr in enumerate(thresholds):
        out[f"accuracy_{str(np.round(thr, 2))}"] = accuracies[i]
    out["msa"] = msa
    out["#pred"] = pred_count
    out["#actual"] = actual_count

    return out


def export_results(
    scores_dict,
    ds_name,
    args,
):
    export_path = f"{args.output_dir}/evaluation"
    os.makedirs(export_path, exist_ok=True)
    output_path = f"{export_path}/{args.model_name}_test_results.csv"
    print("Evaluation results are saved to:", output_path)

    if os.path.exists(output_path):
        results = pd.read_csv(output_path)
    else:
        results = None

    res = pd.DataFrame([scores_dict])
    res.insert(0, "dataset", ds_name)

    if results is None:
        results = res
    else:
        results = pd.concat([results, res])
    results.to_csv(output_path, index=False)


def export_average_results(all_scores, args):
    """
    all_scores: list of dictionaries
    """

    # Collect numeric keys (ignore ratio column)
    numeric_keys = [
        k for k in all_scores[0].keys()
        if k != "#pred" and k != "#actual"
    ]

    # Stack values per key
    avg_scores = {}

    for key in numeric_keys:
        values = [score[key] for score in all_scores]
        avg_scores[key] = float(np.mean(values))

    if "#pred" in all_scores[0]:
        avg_scores["#pred"] = np.sum(score["#pred"] for score in all_scores)
    if "#actual" in all_scores[0]:
        avg_scores["#actual"] = np.sum(score["#actual"] for score in all_scores)

    print(
        f"\nAverage evaluation results across all datasets "
        f"for {args.model_name}:\n{avg_scores}"
    )

    export_results(avg_scores, "all-averaged", args)


def evaluate_model(args):

    test_paths = glob(os.path.join(args.sup_input_dir, "test", "*.n5"))
    test_paths.extend(glob(os.path.join(args.sup_input_dir, "test", "*.h5")))
    all_scores = []

    for path in test_paths:
        print("Processing:", path)
        ds_name = os.path.basename(path).split(".")[0]
        ext = os.path.splitext(path)[1].lower()

        if ext in [".h5", ".hdf5"]:
            f = h5py.File(path, "r")
        elif ext in [".n5", ".zarr"]:
            f = z5py.File(path, "r")
        else:
            raise ValueError(f"Unsupported file extension: {ext}")

        labels = f[args.label_key][:]

        # Load existing results and skip prediction/segmentation
        if "mito_em" in args.output_dir:
            with z5py.File(f"{args.output_dir}/evaluation/predictions/{args.model_name}/{ds_name}.n5", 'r') as f:
                seg = f["seg"][:]
        else:
            with h5py.File(f"{args.output_dir}/evaluation/predictions/{args.model_name}/{ds_name}.h5", 'r') as f:
                seg = f["seg"][:]

        # filter segmenation with object min size
        print("filter segmentation ...")
        seg_filtered = np.zeros_like(seg)
        size_filter(seg, seg_filtered, min_size=10000, block_shape=(64, 512, 512), n_threads=8)

        metrics_dict = evaluate_block(seg_filtered, labels)
        print(f"Evaluation scores for {ds_name}:", metrics_dict)
        all_scores.append(metrics_dict)

        export_results(metrics_dict, ds_name, args)
    # Calculate and export average scores across all files
    if all_scores:
        export_average_results(all_scores, args)


if __name__ == "__main__":
    parser = configargparse.ArgumentParser()
    parser.add_argument("-c", "--config", is_config_file=True, help="config file path")

    parser.add_argument("--model_name", type=str, help="Name of the trained model")
    parser.add_argument("--sup_input_dir", type=str, default=None, help="Path to supervised input data directory")
    parser.add_argument("--raw_key", type=str, help="Dataset key for raw data")
    parser.add_argument("--label_key", type=str, help="Dataset key for labels")
    parser.add_argument("--output_dir", type=str, help="Directory where outputs will be saved")

    args = parser.parse_args()

    print(f"Compute prediction and evaluation metrics on the test data for model: {args.model_name}")

    evaluate_model(args)
