from glob import glob
from typing import Any, Dict

import torch
import h5py
import numpy as np
import pandas as pd
import configargparse
import os

import z5py
from skimage.morphology import remove_small_objects
import torch_em
from scipy import ndimage as ndi
import matplotlib.pyplot as plt
from torch_em.util.prediction import predict_with_halo
from micro_match.util import get_unetr_model, get_unet_model, get_raw_transform
from util import instance_to_foreground

def plot_model_channel_predictions(
        image, # better if normalized
        gt,
        model_probs,
        dice_val,
        output_dir=None,
        model_name = 'model name',
        volume_name="volume",
        lbl = 0
):
    """
    image: (Z,Y,X) or (1,Z,Y,X)
    gt: (C,Z,Y,X)
    model_probs: predictions  (C,Z,Y,X)
    model_df: dataframe with columns 'lbl' and 'model_path'
    """

    def pick_valid_z_slice(image, labels):
        """
        Pick z slice containing foreground in labels.
        image: (C,Z,H,W) or (Z,H,W)
        labels: (Z,H,W) binary
        """
        if image.ndim == 4:
            image = image[0]

        if labels.ndim == 3:
            fg = labels.sum(axis=(1, 2))  # -> (Z,)
        else:
            raise ValueError(f"Unexpected label shape {labels.shape}")

        valid = np.where(fg > 0)[0]

        if len(valid):
            z = np.random.choice(valid)
        else:
            z = np.argmax(fg)

        return image[z], z

    probs = torch.from_numpy(model_probs)  # shape (1, Z, Y, X)

    img_slice, z = pick_valid_z_slice(image, gt[0])
    gt_slice = gt[0, z]
    pred_slice = probs[0, z]

    n_cols = 3

    fig, axes = plt.subplots(1, n_cols, figsize=(12, 4))
    axes[0].imshow(img_slice, cmap="gray")
    axes[0].set_title(f"Image (z={z})", fontsize=14)
    axes[0].axis("off")

    axes[1].imshow(gt_slice, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title(f"GT: {lbl}", fontsize=14)
    axes[1].axis("off")

    axes[2].imshow(pred_slice, cmap="gray", vmin=0, vmax=1)
    axes[2].set_title(f"Pred: {lbl}\nDice={dice_val:.3f} (slice)", fontsize=14)
    axes[2].axis("off")

    plt.suptitle(f"Model: {model_name}", fontsize=20)
    plt.tight_layout()

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        plt.savefig(
            os.path.join(output_dir, f"{volume_name}_model {model_name}.png"),
            dpi=150,
            bbox_inches="tight",
        )
    plt.close(fig)

    return z

def load_model(args):
    """
    Load a pre-trained model from a checkpoint file.
    """
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    if args.backbone == "sam2" and args.model_type == "hvit_t_em_organelles":
        init_decoder = True
    else:
        init_decoder = False

    if args.backbone is not None:
        model = get_unetr_model(
            ndim=args.ndim,
            backbone=args.backbone,
            model_type=args.model_type,
            out_channels=args.out_channels,
            init_decoder=init_decoder
        )

    else:
        model = get_unet_model(ndim=args.ndim, out_channels=args.out_channels)

    if args.checkpoint:
        model = torch_em.util.load_model(checkpoint=args.checkpoint, model=model, device=device)
    else:
        checkpoint_path = f"{args.output_dir}/checkpoints/{args.model_name}/best.pt" # Take checkpoints from output directory
        model = torch_em.util.load_model(checkpoint=checkpoint_path, model=model, device=device)
    return model


def predict(data, model, args):
    """
    Run a prediction using a trained model on the given data.
    """

    gpu_ids = ["cuda"] if torch.cuda.is_available() else ["cpu"]

    preprocess_3d , _ = get_raw_transform(args.backbone)

    z, y, x = args.patch_shape
    factor = dict(zip(["z", "y", "x"], args.halo_shape))
    halo = {k: int(v * factor[k]) for k, v in {"z": z, "y": y, "x": x}.items()}
    tile = {k: v - 2 * halo[k] for k, v in {"z": z, "y": y, "x": x}.items()}
    tiling = {"tile": tile, "halo": halo}
    block_shape = [tiling["tile"]["z"], tiling["tile"]["x"], tiling["tile"]["y"]]
    halo = [tiling["halo"]["z"], tiling["halo"]["x"], tiling["halo"]["y"]]

    print(f"halo: {halo}, block shape: {block_shape}")

    pred = predict_with_halo(
        data,
        model,
        gpu_ids=gpu_ids,
        block_shape=block_shape,
        halo=halo,
        preprocess=preprocess_3d,
    )
    return pred

def matching_pixelwise(
        segmentation: np.ndarray,
        groundtruth: np.ndarray,
) -> Dict[str, float]:
    """
    Compute pixel-wise semantic segmentation metrics.

    Works for binary or multi-class segmentation.
    """

    assert segmentation.shape == groundtruth.shape, \
        "segmentation and groundtruth must have the same shape"

    # Flatten
    pred = segmentation.flatten()
    gt = groundtruth.flatten()

    # Foreground (class 1) confusion counts
    tp = np.sum((pred == 1) & (gt == 1))
    fp = np.sum((pred == 1) & (gt == 0))
    fn = np.sum((pred == 0) & (gt == 1))
    tn = np.sum((pred == 0) & (gt == 0))
    print(f'tp: {tp}, fp: {fp}, fn: {fn}, tn: {tn}')

    # Metrics
    dice = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    pixel_accuracy = (tp + tn) / (tp + tn + fp + fn)

    return {
        "dice_fg": float(dice),
        "iou_fg": float(iou),
        "precision_fg": float(precision),
        "recall_fg": float(recall),
        "pixel_accuracy": float(pixel_accuracy),
    }

def segment_from_prob(pred, min_size=10, thr = 0.5):
    """
    Segment from foreground and boundary predictions.
    """
    seg = (pred > thr)
    seg = remove_small_objects(seg, min_size=min_size, connectivity=3) # Deside if filter small objects or not
    return seg.astype(np.uint8)

def clean_semantic_segment(fg_prob, bound_prob, fg_thresh=0.5, bound_thresh=0.4):
    sure_fg = fg_prob > fg_thresh
    not_edge = bound_prob < bound_thresh
    sharp_mask = np.logical_and(sure_fg, not_edge)

    final_binary_mask = ndi.binary_fill_holes(sharp_mask).astype(np.float32)

    return final_binary_mask

def evaluate_block(
    seg: np.ndarray,
    labels: np.ndarray,
) -> Dict[str, Any]:
    """
    Compute all required statistics for a *single* segmentation block.
    """
    print(seg.shape, labels.shape)
    if seg.shape != labels.shape:
        raise ValueError("segmentation and labels must have the same shape")

    stats = matching_pixelwise(segmentation=seg, groundtruth=labels)
    stats = {k: float(v) for k, v in stats.items()}

    out = {}

    out["pixel_accuracy"] = stats["pixel_accuracy"]
    out["dice_fg"] = stats["dice_fg"]
    out["iou_fg"] = stats["iou_fg"]
    out["precision_fg"] = stats["precision_fg"]
    out["recall_fg"] = stats["recall_fg"]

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

    test_paths = glob(os.path.join(args.sup_input_dir, "test", "*.h5"))

    transform = instance_to_foreground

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
            seg = segment_from_prob(pred, min_size=10, thr = args.prob_threshold)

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

        binary_true_label = transform(labels)

        binary_true_label = np.expand_dims(binary_true_label, axis=0)  # Add batch dimension [B, C, X, Y, Z]
        print(seg.shape, binary_true_label.shape)
        metrics_dict = evaluate_block(seg, binary_true_label)
        print(f"Evaluation scores for {ds_name}:", metrics_dict)
        all_scores.append(metrics_dict)

        dice_fg = metrics_dict['dice_fg']

        if args.store_img and not args.no_export:
            print(f"Saved snapshot for {ds_name}")

            preprocess_3d, _ = get_raw_transform(args.backbone)
            image = preprocess_3d(raw)
            export_path = f"{args.output_dir}/evaluation/predictions/{args.model_name}"
            plot_model_channel_predictions(
                image=image,  # better if normalized
                gt=binary_true_label,  # (1,h,w,l)
                model_probs=pred,
                dice_val=dice_fg,
                output_dir=export_path,
                model_name=args.model_name,
                volume_name=ds_name,
                lbl=args.class_id
            )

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

    parser.add_argument("--patch_shape", type=int, nargs=3, help="Patch shape as three integers")
    parser.add_argument("--batch_size", type=int, help="Training batch size")
    parser.add_argument("--n_iterations", type=int, help="Number of iterations")
    parser.add_argument("--n_samples_train", type=int, default=None, help="Number of training samples")
    parser.add_argument("--n_samples_val", type=int, default=None, help="Number of validation samples")
    parser.add_argument("--learning_rate", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--scheduler_factor", type=float, default=0.9, help="LR scheduler factor")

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

    parser.add_argument(
        "--store_img", action="store_true", default=False, help="Store prediction snapshots"
    )

    parser.add_argument(
        "--prob_threshold", type=float, default=0.9, help="Probability threshold for labeling"
    )
    parser.add_argument("--halo_shape", default = (0.25, 0.25, 0.25), type=float, nargs=3,
                        help="Halo shape as three integers")

    args, unknown = parser.parse_known_args()

    print(args)
    print("Ignored:", unknown)

    print(f"Compute prediction and evaluation metrics on the test data for model: {args.model_name}")

    # if "mito_em" in args.sup_input_dir:
    #     print("Min instance size: 10.000")
    # elif "seymour" in args.sup_input_dir:
    #     print("Min instance size: 10.000")

    evaluate_model(args)
