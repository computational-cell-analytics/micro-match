from typing import Any, Dict, List
import torch
import z5py
import numpy as np
import pandas as pd
import configargparse
import os
from glob import glob

import torch_em
from micro_sam.training.util import identity
from torch_em.util.prediction import predict_with_halo
from torch_em.util.segmentation import watershed_from_components
from micro_match.util import get_unetr_model, get_unet_model
from elf.evaluation import matching, mean_segmentation_accuracy


def load_model(args):
    """
    Load a pre-trained model from a checkpoint file.
    """
    if args.backbone is not None:
        model = get_unetr_model(
            ndim=args.ndim,
            backbone=args.backbone,
            model_type=args.model_type,
            out_channels=args.out_channels,
        )
    else:
        model = get_unet_model(ndim=args.ndim, out_channels=args.out_channels)

    checkpoint_path = f"{args.output_dir}/checkpoints/{args.model_name}/best.pt"
    model = torch_em.util.load_model(checkpoint=checkpoint_path, model=model, device='cpu')
    return model


def predict(data, model, args):
    """
    Run a prediction using a trained model on the given data.
    """

    gpu_ids = ["cuda"] if torch.cuda.is_available() else ["cpu"]
    if "seymour" in args.output_dir:
        halo = [1, 0, 0]
    else:
        halo = [1, 64, 64]

    block_shape = [p - 2*h for p, h in zip(args.patch_shape, halo)]
    print(f"halo: {halo}, block shape: {block_shape}")

    if args.backbone is not None:
        preprocess_3d = identity
    else:
        preprocess_3d = None

    pred = predict_with_halo(
        data,
        model,
        gpu_ids=gpu_ids,
        block_shape=block_shape,
        halo=halo,
        preprocess=preprocess_3d,
    )
    return pred


def segment_from_boundaries(pred, min_size=10000):
    """
    Segment nuclei from foreground and boundary predictions and save the results to an .n5 file.
    """

    foreground, boundaries = pred
    seg = watershed_from_components(
        boundaries,
        foreground,
        min_size,
        threshold1=0.5,
        threshold2=0.5,
    )
    return seg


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
    model = get_unetr_model(
        ndim=args.ndim,
        backbone=args.backbone,
        model_type=args.model_type,
        out_channels=args.out_channels,
        init_decoder=args.init_decoder,
    )

    test_paths = glob(os.path.join(args.sup_input_dir, "test", "*.n5"))
    all_scores = []

    for path in test_paths:
        print("Processing:", path)
        ds_name = os.path.basename(path).split(".")[0]

        f = z5py.File(path, 'r')
        raw = f[args.raw_key][:].astype(np.float32)
        labels = f[args.label_key][:]

        pred = predict(raw, model, args)
        seg = segment_from_boundaries(pred, min_size=10000)

        # store prediction/segmentation for later
        if args.store_pred:
            export_path = f"{args.output_dir}/evaluation/predictions/{args.model_name}"
            os.makedirs(export_path, exist_ok=True)
            f = z5py.File(f"{args.output_dir}/evaluation/predictions/{args.model_name}/{ds_name}.n5", 'w')
            f.create_dataset("raw", data=raw, compression='gzip')
            f.create_dataset("labels", data=labels, compression='gzip')
            f.create_dataset("pred", data=pred, compression='gzip')
            f.create_dataset("seg", data=seg, compression='gzip')

        metrics_dict = evaluate_block(seg, labels)
        print(f"Evaluation scores for {ds_name}:", metrics_dict)
        all_scores.append(metrics_dict)

        export_results(metrics_dict, ds_name, args)
    # Calculate and export average scores across all files
    if all_scores and not args.no_export:
        export_average_results(all_scores, args)


if __name__ == "__main__":
    parser = configargparse.ArgumentParser()
    parser.add_argument("-c", "--config", is_config_file=True, help="config file path")

    parser.add_argument("--model_name", type=str, help="Name of the trained model")
    parser.add_argument("--sup_input_dir", type=str, default=None, help="Path to supervised input data directory")
    parser.add_argument("--raw_key", type=str, help="Dataset key for raw data")
    parser.add_argument("--label_key", type=str, help="Dataset key for labels")
    parser.add_argument("--output_dir", type=str, help="Directory where outputs will be saved")

    parser.add_argument("--ndim", type=int, help="Number of dimensions (2 or 3)")
    parser.add_argument("--backbone", type=str, default=None, help="UNETR backbone")
    parser.add_argument("--model_type", type=str, default=None, help="Model type (vit_t, vit_b, ...)")
    parser.add_argument(
        "--init_decoder", action="store_true", default=False, help="Load microsam decoder weights"
    )
    parser.add_argument("--out_channels", type=int, default=2, help="Number of output channels")
    parser.add_argument("--patch_shape", type=int, nargs=3, help="Patch shape as three integers")

    parser.add_argument("--eval_input_dir", type=str, default=None, help="Path to evaluation input directory")
    parser.add_argument(
        "--store_pred", action="store_true", default=False, help="Store prediction and segmentation results"
    )

    args = parser.parse_args()

    print(f"Compute prediction and evaluation metrics on the test data for model: {args.model_name}")

    evaluate_model(args)
