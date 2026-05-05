import os
from glob import glob
from pathlib import Path
import numpy as np
import configargparse
import torch
import torch_em
import torch_em.self_training as self_training
from micro_sam.training.util import identity

from micro_match.dataloaders import get_supervised_loader
from micro_match.util import get_unetr_model_wo_range_checks
from supervised_warmup import train_supervised

def train_supervised(args):

    assert args.ndim == 2 or args.ndim == 3, f"Number of dimensions must be 2 or 3, got ndim={args.ndim}"

    raw_transform = identity

    transforms = [
        args.boundary_transform,
        args.distance_transform,
        args.affinity_transform,
    ]
    # check if only one transform is enabled
    if sum(transforms) != 1:
        raise ValueError(
            "You must enable exactly one of the transforms:\n"
            "  * --boundary_transform (requires out_channels == 2)\n"
            "  * --distance_transform (requires out_channels == 3)\n"
            "  * --affinity_transform (requires out_channels == 3)\n"
            f"Current values:\n"
            f"  boundary_transform={args.boundary_transform}\n"
            f"  distance_transform={args.distance_transform}\n"
            f"  affinity_transform={args.affinity_transform}"
        )

    if args.boundary_transform:
        assert (
            args.out_channels == 2
        ), f"Output channels must be 2 when using boundary transform, got out_channels={args.out_channels}"
    if args.distance_transform or args.affinity_transform:
        assert (
            args.out_channels == 3
        ), f"Output channels must be 3 when using distance transform or affinity transform, \
            got out_channels={args.out_channels}"

    train_paths = glob(os.path.join(args.sup_input_dir, "train", "*.n5"))
    train_paths.extend(glob(os.path.join(args.sup_input_dir, "train", "*.h5")))
    val_paths = glob(os.path.join(args.sup_input_dir, "val", "*.n5"))
    val_paths.extend(glob(os.path.join(args.sup_input_dir, "val", "*.h5")))
    print(f"Found {len(train_paths)} training and {len(val_paths)} validation blocks.")

    train_loader = get_supervised_loader(
        data_paths=train_paths,
        raw_key=args.raw_key,
        label_key=args.label_key,
        ndim=args.ndim,
        patch_shape=args.patch_shape,
        batch_size=args.batch_size,
        n_samples=args.n_samples_train,
        raw_transform=raw_transform,
        add_boundary_transform=args.boundary_transform,
        add_distance_transform=args.distance_transform,
        add_affinity_transform=args.affinity_transform,
    )

    val_loader = get_supervised_loader(
        data_paths=val_paths,
        raw_key=args.raw_key,
        label_key=args.label_key,
        ndim=args.ndim,
        patch_shape=args.patch_shape,
        batch_size=args.batch_size,
        n_samples=args.n_samples_val,
        raw_transform=raw_transform,
        add_boundary_transform=args.boundary_transform,
        add_distance_transform=args.distance_transform,
        add_affinity_transform=args.affinity_transform,
    )

    model = get_unetr_model_wo_range_checks(
        ndim=args.ndim,
        backbone=args.backbone,
        model_type=args.model_type,
        init_decoder=args.init_decoder,
        out_channels=args.out_channels,
    )

    trainer = torch_em.default_segmentation_trainer(
        name=f"{args.model_name}-warmup",
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        learning_rate=args.learning_rate,
        mixed_precision=True,
        log_image_interval=100,
        compile_model=False,
        save_root=args.output_dir,
    )
    trainer.fit(args.sup_warm_up_iterations)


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

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    print("Start training with the following arguments:\n", args)

    warmup_ckpt = f"{args.output_dir}/checkpoints/{args.model_name}-warmup/best.pt"

    print(f"Start supervised warm-up training for {args.sup_warm_up_iterations} iterations...")
    train_supervised(args)
    args.checkpoint = warmup_ckpt
