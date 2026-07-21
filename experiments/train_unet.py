import os
import configargparse
from glob import glob

import torch_em

from micro_match.dataloaders import get_supervised_loader
from micro_match.util import get_unet_model, get_raw_transform


def train_model(args):

    assert args.ndim == 2 or args.ndim == 3, f"Number of dimensions must be 2 or 3, got ndim={args.ndim}"

    backbone = None
    raw_transform, _ = get_raw_transform(backbone)

    transforms = [
        args.boundary_transform,
        args.distance_transform,
        args.affinity_transform,
    ]
    # check if only one transform is enabled
    if sum(transforms) != 1:
        raise ValueError(
            "You must enable exactly one of the transforms:\n"
            "  * --boundary_transform      (requires out_channels == 2)\n"
            "  * --distance_transform      (requires out_channels == 3)\n"
            "  * --affinity_transform      (requires out_channels == 3)\n"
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

    train_paths = glob(os.path.join(args.sup_input_dir, "train", f"*.{args.file_end}"))
    val_paths = glob(os.path.join(args.sup_input_dir, "val", f"*.{args.file_end}"))
    print(train_paths)
    print(val_paths)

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

    model = get_unet_model(ndim=args.ndim, out_channels=args.out_channels)

    trainer = torch_em.default_segmentation_trainer(
        name=args.model_name,
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        learning_rate=args.learning_rate,
        mixed_precision=True,
        log_image_interval=100,
        compile_model=False,
        save_root=args.output_dir,
    )
    trainer.fit(args.n_iterations)


if __name__ == "__main__":
    parser = configargparse.ArgumentParser()
    parser.add_argument("-c", "--config", is_config_file=True, help="config file path")

    parser.add_argument("--file_end", type=str, default = 'n5', help="h5, n5, etc")
    parser.add_argument("--model_name", type=str, help="Name of the trained model")
    parser.add_argument("--sup_input_dir", type=str, help="Path to supervised input data directory")
    parser.add_argument("--raw_key", type=str, help="Dataset key for raw data")
    parser.add_argument("--label_key", type=str, help="Dataset key for labels")
    parser.add_argument("--output_dir", type=str, help="Directory where outputs will be saved")

    parser.add_argument("--ndim", type=int, help="Number of dimensions (2 or 3)")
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

    args, unknown = parser.parse_known_args()

    print("Ignored:", unknown)

    print("Start training with the following arguments:\n", args)

    train_model(args)
