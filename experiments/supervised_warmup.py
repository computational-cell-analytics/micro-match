import os
from glob import glob
import torch_em

from micro_match.dataloaders import get_supervised_loader
from micro_match.util import get_unet_model, get_unetr_model, normalize_percentile_to_0_1, normalize_percentile_to_0_255


def train_supervised(args):

    assert args.ndim == 2 or args.ndim == 3, f"Number of dimensions must be 2 or 3, got ndim={args.ndim}"

    if args.backbone in ("sam2", "dinov2", "dinov3"):
        raw_transform = normalize_percentile_to_0_1
    elif args.backbone is not None:
        raw_transform = normalize_percentile_to_0_255
    else:
        raw_transform = normalize_percentile_to_0_1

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

    if args.backbone is not None:
        model = get_unetr_model(
            ndim=args.ndim,
            backbone=args.backbone,
            model_type=args.model_type,
            init_decoder=args.init_decoder,
            out_channels=args.out_channels,
        )
    else:
        model = get_unet_model(ndim=args.ndim, out_channels=args.out_channels)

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


def train_da_supervised(args):

    assert args.ndim == 2 or args.ndim == 3, f"Number of dimensions must be 2 or 3, got ndim={args.ndim}"

    if args.backbone in ("sam2", "dinov2", "dinov3"):
        raw_transform = normalize_percentile_to_0_1
    elif args.backbone is not None:
        raw_transform = normalize_percentile_to_0_255
    else:
        raw_transform = normalize_percentile_to_0_1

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

    train_paths = glob(os.path.join(args.da_sup_input_dir, "train", "*.n5"))
    train_paths.extend(glob(os.path.join(args.da_sup_input_dir, "train", "*.h5")))
    val_paths = glob(os.path.join(args.da_sup_input_dir, "val", "*.n5"))
    val_paths.extend(glob(os.path.join(args.da_sup_input_dir, "val", "*.h5")))

    print(f"Found {len(train_paths)} training and {len(val_paths)} validation blocks.")

    train_loader = get_supervised_loader(
        data_paths=train_paths,
        raw_key=args.da_raw_key,
        label_key=args.da_label_key,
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
        raw_key=args.da_raw_key,
        label_key=args.da_label_key,
        ndim=args.ndim,
        patch_shape=args.patch_shape,
        batch_size=args.batch_size,
        n_samples=args.n_samples_val,
        raw_transform=raw_transform,
        add_boundary_transform=args.boundary_transform,
        add_distance_transform=args.distance_transform,
        add_affinity_transform=args.affinity_transform,
    )

    if args.backbone is not None:
        model = get_unetr_model(
            ndim=args.ndim,
            backbone=args.backbone,
            model_type=args.model_type,
            init_decoder=args.init_decoder,
            out_channels=args.out_channels,
        )
    else:
        model = get_unet_model(ndim=args.ndim, out_channels=args.out_channels)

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
