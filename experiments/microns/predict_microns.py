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

def evaluate_model(args):
    model = load_model(args)

    if args.sup_input_dir is not None:
        test_paths = glob(os.path.join(args.sup_input_dir, "test", "*.h5"))
    else:
        test_paths = glob(os.path.join(args.eval_input_dir, "*.h5"))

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
            seg = segment_from_prob(pred, min_size=100, thr = args.prob_threshold)

            # store prediction/segmentation for later
            if args.store_pred:
                export_path = f"{args.output_dir}/evaluation/predictions/{args.model_name}"
                os.makedirs(export_path, exist_ok=True)
                f = h5py.File(f"{args.output_dir}/evaluation/predictions/{args.model_name}/{ds_name}_segmentation.h5", 'w')
                # f.create_dataset("raw", data=raw, compression='gzip')
                # f.create_dataset("labels", data=labels, compression='gzip')
                f.create_dataset("pred", data=pred, compression='gzip')
                # f.create_dataset("seg", data=seg, compression='gzip')

            if args.no_export:
                continue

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

    parser.add_argument("--ndim", type=int, help="Number of dimensions (2 or 3)")
    parser.add_argument("--backbone", type=str, default=None, help="UNETR backbone")
    parser.add_argument("--model_type", type=str, default=None, help="Model type (vit_t, vit_b, ...)")

    parser.add_argument("--out_channels", type=int, default=2, help="Number of output channels")

    parser.add_argument("--patch_shape", type=int, nargs=3, help="Patch shape as three integers")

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

    print("Ignored:", unknown)

    print(f"Compute prediction and evaluation metrics on the test data for model: {args.model_name}")
    print("Start evaluation with the following arguments:\n", args)

    evaluate_model(args)
