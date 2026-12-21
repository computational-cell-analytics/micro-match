import torch
import z5py
import numpy as np
import pandas as pd
import configargparse
import os

import torch_em
from micro_sam.v1.training.util import identity
from torch_em.transform.raw import standardize
from torch_em.util.prediction import predict_with_halo
from torch_em.util.segmentation import watershed_from_components
from micro_match.util import open_file, get_paths, get_unetr_model, get_unet_model, normalize_percentile_to_0_1, normalize_percentile_to_0_255
from elf.evaluation import matching, symmetric_best_dice_score


def load_model(args):
    """
    Load a pre-trained model from a checkpoint file.
    """
    if args.backbone is not None:
        model = get_unetr_model(
            ndim=args.ndim, backbone=args.backbone, model_type=args.model_type, out_channels=args.out_channels,
            decoder=args.decoder,
        )
    else:
        model = get_unet_model(ndim=args.ndim, out_channels=args.out_channels)

    checkpoint_path = f"{args.output_dir}/checkpoints/{args.model_name}/best.pt"
    print("Load model from:", checkpoint_path)
    model = torch_em.util.load_model(checkpoint=checkpoint_path, model=model, device='cpu')
    return model


def preprocess_unet_2d(inp):
    inp = standardize(inp)
    inp = np.squeeze(inp, axis=0)
    return inp


def preprocess_unetr_2d_0_1(inp):
    inp = normalize_percentile_to_0_1(inp)
    inp = np.squeeze(inp, axis=0)
    return inp

def preprocess_unetr_2d_0_255(inp):
    inp = normalize_percentile_to_0_255(inp)
    inp = np.squeeze(inp, axis=0)
    return inp


def postprocess_2d(inp):
    inp = np.expand_dims(inp, axis=1)
    return inp


def predict(data, model, args):
    """
    Run a prediction using a trained model on the given data.
    """

    gpu_ids = ["cuda"] if torch.cuda.is_available() else ["cpu"]
    halo = [0, 0, 0]

    block_shape = [p - 2*h for p, h in zip(args.patch_shape, halo)]
    print(block_shape)

    if args.backbone in ("sam2", "dinov2", "dinov3"):
        preprocess_2d = preprocess_unetr_2d_0_1
    elif args.backbone is not None:
        preprocess_2d = preprocess_unetr_2d_0_255
    else:
        preprocess_2d = preprocess_unet_2d

    pred = predict_with_halo(
        data,
        model,
        gpu_ids=gpu_ids,
        block_shape=block_shape,
        halo=halo,
        preprocess=preprocess_2d,
        postprocess=postprocess_2d,
    )
    return pred


def segment_from_boundaries(pred, min_size=100):
    """
    Segment nuclei from foreground and boundary predictions and save the results to an .n5 file.
    """

    foreground, boundaries = pred
    seg = np.zeros_like(foreground, dtype=np.uint32)
    z_slices = foreground.shape[0]

    for z in range(z_slices):
        boundaries_2d = boundaries[z]
        foreground_2d = foreground[z]
        seg_2d = watershed_from_components(
            boundaries_2d,
            foreground_2d,
            min_size,
            threshold1=0.5,
            threshold2=0.5,
        )
        seg[z] = seg_2d
    return seg


def evaluate(seg, labels):
    assert seg.shape == labels.shape

    stats = matching(segmentation=seg, groundtruth=labels, threshold=0.5, criterion="iou", ignore_label=0)
    stats = {k: float(v) for k, v in stats.items()}
    sbd = float(symmetric_best_dice_score(segmentation=seg, groundtruth=labels))

    pred_count = len(set(seg.flatten())) - (1 if 0 in seg else 0)
    actual_count = len(set(labels.flatten())) - (1 if 0 in labels else 0)
    ratio_str = f"{pred_count} / {actual_count}"

    return [stats["f1"], stats["precision"], stats["recall"], sbd, ratio_str]


def export_results(
    scores,
    ds_name,
    args,
):
    export_path = f"{args.output_dir}/evaluation"
    os.makedirs(export_path, exist_ok=True)
    output_path = f"{export_path}/{args.model_name}_test_results.csv"

    if os.path.exists(output_path):
        results = pd.read_csv(output_path)
    else:
        results = None

    res = pd.DataFrame(
        [[ds_name] + scores],
        columns=["dataset", "f1-score", "precision", "recall", "SBD score", "#pred / #actual"]
    )
    if results is None:
        results = res
    else:
        results = pd.concat([results, res])
    results.to_csv(output_path, index=False)


def export_average_results(all_scores, args):
    # Separate numeric scores (first 4 columns: f1, precision, recall, sbd)
    numeric_scores = []

    for score_list in all_scores:
        # Take only the first 4 numeric values (f1, precision, recall, sbd)
        numeric_scores.append(score_list[:4])

    # Convert numeric scores to numpy array and calculate mean
    numeric_array = np.array(numeric_scores, dtype=float)
    avg_scores_numeric = np.mean(numeric_array, axis=0).tolist()

    # Create average scores list with blank string columns
    # [f1, precision, recall, sbd, avg_score, ""]
    avg_scores = avg_scores_numeric + [""]  # Blank string for avg_score column

    print(f"Average evaluation results across all datasets for {args.model_name}:\n {avg_scores}")

    export_results(avg_scores, "all-averaged", args)


def evaluate_model(args):
    model = load_model(args)

    test_paths = get_paths(args.sup_input_dir, "test")
    all_scores = []

    for path in test_paths:
        print("Processing:", path)
        ds_name = os.path.basename(path).split(".")[0]

        f = open_file(path)
        raw = f[args.raw_key][:].astype(np.float32)
        labels = f[args.label_key][:]

        pred = predict(raw, model, args)
        seg = segment_from_boundaries(pred)

        # store prediction/segmentation for later
        if args.store_pred:
            export_path = f"{args.output_dir}/evaluation/predictions/{args.model_name}"
            os.makedirs(export_path, exist_ok=True)
            f = z5py.File(f"{args.output_dir}/evaluation/predictions/{args.model_name}/{ds_name}.n5", 'w')
            f.create_dataset("raw", data=raw, compression='gzip')
            f.create_dataset("labels", data=labels, compression='gzip')
            f.create_dataset("pred", data=pred, compression='gzip')
            f.create_dataset("seg", data=seg, compression='gzip')

        # evaluate in 2d
        z_slices = raw.shape[0]
        for z in range(z_slices):
            seg_2d = seg[z]
            labels_2d = labels[z]
            scores_2d = evaluate(seg_2d, labels_2d)
            all_scores.append(scores_2d)

            export_results(scores_2d, f"{ds_name}_slice_{z}", args)

    # Calculate and export average scores across all files
    if all_scores:
        export_average_results(all_scores, args)


if __name__ == "__main__":
    parser = configargparse.ArgumentParser()
    parser.add_argument("-c", "--config", is_config_file=True, help="config file path")

    parser.add_argument("--model_name", type=str, help="Name of the trained model")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to source model checkpoint")
    parser.add_argument("--unsup_input_dir", type=str, help="Path to unsupervised input data directory")
    parser.add_argument("--sup_input_dir", type=str, help="Path to supervised input data directory")
    parser.add_argument("--raw_key", type=str, help="Dataset key for raw data")
    parser.add_argument("--label_key", type=str, help="Dataset key for labels")
    parser.add_argument("--output_dir", type=str, help="Directory where outputs will be saved")

    parser.add_argument("--sup_warm_up_epochs", type=int, default=0, help="Supervised training warm-up epochs")
    parser.add_argument("--ndim", type=int, help="Number of dimensions (2 or 3)")
    parser.add_argument("--backbone", type=str, default=None, help="UNETR backbone")
    parser.add_argument("--model_type", type=str, default=None, help="Model type (vit_t, vit_b, ...)")
    parser.add_argument(
        "--init_decoder", action="store_true", default=False, help="Load microsam decoder weights"
    )
    parser.add_argument(
        "--decoder", type=str, default="unetr", choices=["unetr", "hiera_u"],
        help="Decoder of the UNETR: 'unetr' or 'hiera_u' (HybridUNETR, needs the sam2 backbone)"
    )
    parser.add_argument("--out_channels", type=int, default=2, help="Number of output channels")
    parser.add_argument("--boundary_transform", action="store_true", default=True, help="Add boundary transform to labels")
    parser.add_argument("--distance_transform", action="store_true", default=False, help="Add distance transform to labels")
    parser.add_argument("--patch_shape", type=int, nargs=3, help="Patch shape as three integers")
    parser.add_argument("--batch_size", type=int, help="Training batch size")
    parser.add_argument("--n_iterations", type=int, help="Number of iterations")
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
    parser.add_argument("--ct_last_step_epoch", type=int, default=None, help="Last step epoch for ct scheduler")
    parser.add_argument("--ct_patience", type=int, default=5, help="Patience before updating confidence threshold")
    parser.add_argument("--min_ct", type=float, default=0.5, help="Minimum confidence threshold")
    parser.add_argument("--max_ct", type=float, default=0.9, help="Maximum confidence threshold")
    parser.add_argument("--ct_step", type=float, default=0.05, help="Confidence threshold step")
    parser.add_argument(
        "--ct_warm_up_epochs", type=int, default=0, help="Number of warm-up epochs for confidence threshold scheduler"
    )
    parser.add_argument(
        "--complementary_dropout", action="store_true", default=False, help="Complementary feature dropout"
    )

    parser.add_argument(
        "--store_pred", action="store_true", default=False, help="Store prediction and segmentation results"
    )

    args = parser.parse_args()

    evaluate_model(args)
