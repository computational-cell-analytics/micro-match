from typing import Any, Dict
import torch
import z5py
import h5py
import numpy as np
import pandas as pd
import configargparse
import os
from glob import glob
from scipy import ndimage as ndi
from skimage.morphology import remove_small_objects

import torch_em
from micro_sam.training.util import identity
from torch_em.util.prediction import predict_with_halo
from torch_em.util.segmentation import watershed_from_components
from micro_match.util import get_unetr_model, get_unet_model, get_raw_transform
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

    preprocess_3d, _ = get_raw_transform(args.backbone)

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

def segment_from_affinities(pred, threshold=0.5, min_size=100):
    """
    Simple instance segmentation from affinity predictions.
    """

    # pred shape: (3, Z, Y, X)
    aff_z, aff_y, aff_x = pred

    # Require all three affinities to agree
    mask = (aff_z > threshold)
    mask &= (aff_y > threshold)
    mask &= (aff_x > threshold)

    mask = remove_small_objects(mask, min_size=min_size)

    seg, _ = ndi.label(mask)

    return seg.astype(np.uint32)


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
    model = load_model(args)

    if args.sup_input_dir is None:
        test_paths = glob(os.path.join(args.eval_input_dir, "test", "*.h5"))
    else:
        test_paths = glob(os.path.join(args.sup_input_dir, "test", "*.h5"))
    all_scores = []

    for path in test_paths:
        print("Processing:", path)
        ds_name = os.path.basename(path).split(".")[0]
        ext = os.path.basename(path).split(".")[1]

        if args.only_export:
            # Load existing results and skip prediction/segmentation
            if ext == "n5":
                f = z5py.File(f"{args.output_dir}/evaluation/predictions/{args.model_name}/{ds_name}.n5", 'r')
            elif ext == "h5":
                f = h5py.File(f"{args.output_dir}/evaluation/predictions/{args.model_name}/{ds_name}.h5", 'r')
            seg = f["seg"][:]
            labels = f["labels"][:]
        else:
            if ext == "n5":
                f = z5py.File(path, 'r')
            elif ext == "h5":
                f = h5py.File(path, 'r')
            raw = f[args.raw_key][:].astype(np.float32)
            labels = f[args.label_key][:]

            pred = predict(raw, model, args)

            for i, name in enumerate(["z", "y", "x"]):
                print(
                    name,
                    pred[i].min(),
                    pred[i].max(),
                    pred[i].mean()
                )

            if args.affinity_transform:
                print('Segment from affinities')
                seg = segment_from_affinities(pred, min_size=10)
                print(seg.unique())
            else:
                print('Segment from boundaries')
                seg = segment_from_boundaries(pred, min_size=10)

            # store prediction/segmentation for later
            if args.store_pred:
                export_path = f"{args.output_dir}/evaluation/predictions/{args.model_name}"
                os.makedirs(export_path, exist_ok=True)
                f = h5py.File(f"{args.output_dir}/evaluation/predictions/{args.model_name}/{ds_name}.h5", 'w')
                # f.create_dataset("raw", data=raw, compression='gzip')
                # f.create_dataset("labels", data=labels, compression='gzip')
                f.create_dataset("pred", data=pred, compression='gzip')
                f.create_dataset("seg", data=seg, compression='gzip')

            if args.no_export:
                continue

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
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to source model checkpoint")
    parser.add_argument("--unsup_input_dir", type=str, help="Path to unsupervised input data directory")
    parser.add_argument("--sup_input_dir", type=str, default=None, help="Path to supervised input data directory")
    parser.add_argument("--raw_key", type=str, help="Dataset key for raw data")
    parser.add_argument("--label_key", type=str, help="Dataset key for labels")
    parser.add_argument("--output_dir", type=str, help="Directory where outputs will be saved")

    parser.add_argument(
        "--domain_adaptation", action="store_true", default=False, help="Enable domain adaptation"
    )
    parser.add_argument("--sup_warm_up_iterations", type=int, default=0, help="Supervised training warm-up iterations")
    parser.add_argument("--da_unsup_input_dir", type=str, default=None, help="Path to unsupervised input directory")
    parser.add_argument("--da_sup_input_dir", type=str, default=None, help="Path to supervised input directory")
    parser.add_argument("--da_raw_key", type=str, default=None, help="Dataset key for raw data")
    parser.add_argument("--da_label_key", type=str, default=None, help="Dataset key for labels")

    parser.add_argument("--ndim", type=int, help="Number of dimensions (2 or 3)")
    parser.add_argument("--backbone", type=str, default=None, help="UNETR backbone")
    parser.add_argument("--model_type", type=str, default=None, help="Model type (vit_t, vit_b, ...)")
    parser.add_argument(
        "--init_decoder", action="store_true", default=False, help="Load microsam decoder weights"
    )
    parser.add_argument("--out_channels", type=int, default=2, help="Number of output channels")
    parser.add_argument(
        "--boundary_transform", action="store_true", default=False, help="Add boundary transform to labels"
    )
    parser.add_argument(
        "--distance_transform", action="store_true", default=False, help="Add distance transform to labels"
    )
    parser.add_argument(
        "--affinity_transform", action="store_true", default=False, help="Add affinity transform to labels"
    )
    parser.add_argument("--patch_shape", type=int, nargs=3, help="Patch shape as three integers")
    parser.add_argument("--batch_size", type=int, help="Training batch size")
    parser.add_argument("--n_iterations", type=int, help="Number of iterations")
    parser.add_argument("--n_samples_train", type=int, default=None, help="Number of training samples")
    parser.add_argument("--n_samples_val", type=int, default=None, help="Number of validation samples")
    parser.add_argument("--learning_rate", type=float, default=1e-4, help="Learning rate")
    parser.add_argument(
        "--confidence_threshold", type=float, default=0.9, help="(Start) Confidence threshold for pseudo labeling"
    )
    parser.add_argument(
        "--ct_scheduler", action="store_true", default=False, help="Confidence threshold scheduler"
    )
    parser.add_argument(
        "--ct_increase", action="store_true", default=False, help="Increase confidence threshold instead of decreasing"
    )
    parser.add_argument("--ct_last_step", type=int, default=None, help="Last iteration for ct scheduler")
    parser.add_argument("--ct_patience", type=int, default=5, help="Patience before updating confidence threshold")
    parser.add_argument("--min_ct", type=float, default=0.5, help="Minimum confidence threshold")
    parser.add_argument("--max_ct", type=float, default=0.9, help="Maximum confidence threshold")
    parser.add_argument("--ct_step", type=float, default=0.05, help="Confidence threshold step")
    parser.add_argument(
        "--ct_warm_up_iterations", type=int, default=0, help="Number of warm-up epochs for ct scheduler"
    )
    parser.add_argument(
        "--complementary_dropout", action="store_true", default=False, help="Complementary feature dropout"
    )
    parser.add_argument("--eval_input_dir", type=str, default=None, help="Path to evaluation input directory")

    parser.add_argument(
        "--store_pred", action="store_true", default=False, help="Store prediction and segmentation results"
    )

    parser.add_argument(
        "--no_export", action="store_true", default=False, help="Do not export results to .csv"
    )

    parser.add_argument(
        "--only_export", action="store_true", default=False, help="Only export results to .csv"
    )

    args, unknown = parser.parse_known_args()

    print("Ignored:", unknown)

    print("Start evaluation with the following arguments:\n", args)

    print(f"Compute prediction and evaluation metrics on the test data for model: {args.model_name}")

    # if "mito_em" in args.sup_input_dir:
    #     print("Min instance size: 10.000")
    # elif "seymour" in args.sup_input_dir:
    #     print("Min instance size: 10.000")

    evaluate_model(args)
