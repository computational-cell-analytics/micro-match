import json
import os
from glob import glob
from utils import GroupLabels, prepare_data_paths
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

    transforms = [
        args.boundary_transform,
        args.distance_transform,
        args.affinity_transform,
    ]
    # check if only one transform is enabled
    if sum(transforms) > 1:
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


    sup_train_paths = prepare_data_paths(args.sup_input_dir, args.data_csv, args.class_id, "train")
    print(f"Found {len(sup_train_paths)} supervised training blocks.")

    with open(args.groupings_json) as f:
        grouping_dict = json.load(f)
        grouping_dict = {int(key): value for key, value in grouping_dict.items()}

    sampler = torch_em.data.sampler.MinForegroundSampler(min_fraction=args.min_fraction, p_reject=args.p_rej)
    pre_label_transform = GroupLabels(grouping_dict, [args.class_id], one_hot=True)

    train_loader = get_supervised_loader(
        data_paths=sup_train_paths,
        raw_key=args.raw_key,
        label_key=args.label_key,
        ndim=args.ndim,
        patch_shape=args.patch_shape,
        batch_size=args.batch_size,
        n_samples=args.n_samples_train,
        raw_transform=identity,
        add_boundary_transform=args.boundary_transform,
        add_distance_transform=args.distance_transform,
        add_affinity_transform=args.affinity_transform,
        sampler=sampler,
        pre_label_transform=pre_label_transform
    )

    # sup_val_paths = glob(os.path.join(args.sup_input_dir, "val", "*"))
    sup_val_paths = prepare_data_paths(args.sup_input_dir, args.data_csv, args.class_id, "val")
    print(f"Found {len(sup_val_paths)} supervised validation blocks.")
    val_loader = get_supervised_loader(
        data_paths=sup_val_paths,
        raw_key=args.raw_key,
        label_key=args.label_key,
        ndim=args.ndim,
        patch_shape=args.patch_shape,
        batch_size=args.batch_size,
        n_samples=args.n_samples_val,
        raw_transform=identity,
        add_boundary_transform=args.boundary_transform,
        add_distance_transform=args.distance_transform,
        add_affinity_transform=args.affinity_transform,
        sampler=sampler,
        pre_label_transform=pre_label_transform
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
