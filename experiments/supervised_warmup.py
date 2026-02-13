import os
from glob import glob

import torch_em
from micro_sam.training.util import identity

from micro_match.dataloaders import get_supervised_loader
from micro_match.util import get_unet_model, get_unetr_model


def train_supervised(args):

    assert args.ndim == 2 or args.ndim == 3, f"Number of dimensions must be 2 or 3, got ndim={args.ndim}"

    if args.backbone is not None:
        print("use identity transform")
        raw_transform = identity
    else:
        raw_transform = None

    train_paths = glob(os.path.join(args.sup_input_dir, "train", "*.n5"))
    val_paths = glob(os.path.join(args.sup_input_dir, "val", "*.n5"))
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
