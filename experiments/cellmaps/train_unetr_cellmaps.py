import json

import configargparse
from glob import glob
import os
import torch
import torch_em

from micro_sam.training.util import identity
# from micro_match.dataloaders import get_supervised_loader
from micro_match.util import get_unetr_model

from utils import GroupLabels, prepare_data_paths

def get_supervised_loader( # from micro_sam.training.util need to add arg
    data_paths,
    raw_key,
    label_key,
    ndim,
    patch_shape,
    batch_size,
    n_samples=None,
    rois=None,
    raw_transform=None,
    add_boundary_transform=False,
    add_distance_transform=False,
    add_affinity_transform=False,
    label_dtype=torch.float32,
    sampler=None,
    pre_label_transform=None
):
    # add affinities
    if add_boundary_transform:
        label_transform = torch_em.transform.BoundaryTransform(add_binary_target=True)
    elif add_distance_transform:
        label_transform = PerObjectDistanceTransform(
            distances=True,
            boundary_distances=True,
            directed_distances=False,
            foreground=True,
            instances=False,
        )
    elif add_affinity_transform:
        label_transform = torch_em.transform.AffinityTransform(
            offsets=[[-1, 0, 0], [0, -1, 0], [0, 0, -1]]
        )
    else:
        label_transform = None
        # label_transform = torch_em.transform.label.connected_components

    num_workers = 4 * batch_size

    if not sampler:
        sampler = torch_em.data.sampler.MinInstanceSampler(min_num_instances=4)

    loader = torch_em.default_segmentation_loader(
        data_paths,
        raw_key,
        data_paths,
        label_key,
        rois=rois,
        sampler=sampler,
        ndim=ndim,
        batch_size=batch_size,
        patch_shape=patch_shape,
        is_seg_dataset=True,
        raw_transform=raw_transform,
        pre_label_transform=pre_label_transform,
        label_transform=label_transform,
        transform=None,  # default transforms
        num_workers=num_workers,
        shuffle=True,
        n_samples=n_samples,
        label_dtype=label_dtype,
    )
    return loader

def train_supervised_unetr(args):

    assert args.ndim == 2 or args.ndim == 3, f"Number of dimensions must be 2 or 3, got ndim={args.ndim}"

    transforms = [
        args.boundary_transform,
        args.distance_transform,
        args.affinity_transform,
    ]
    # check if only one transform is enabled
    if sum(transforms) > 1:
        raise ValueError(
            "You must enable exactly one of the transforms:\n"
            "  * --boundary_transform      (requires out_channels == 2)\n"
            "  * --distance_transform      (requires out_channels == 3)\n"
            "  * --affinity_transform      (requires out_channels == X)\n"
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

    # sup_train_paths = glob(os.path.join(args.sup_input_dir, "train", "*"))
    sup_train_paths = prepare_data_paths(args.sup_input_dir, args.data_csv, args.class_id, "train")
    print(f"Found {len(sup_train_paths)} supervised training blocks.")

    with open(args.groupings_json) as f:
        grouping_dict = json.load(f)
        grouping_dict = {int(key): value for key, value in grouping_dict.items()}

    sampler = torch_em.data.sampler.MinForegroundSampler(min_fraction = args.min_fraction, p_reject = args.p_rej)
    pre_label_transform = GroupLabels(grouping_dict, [args.class_id], one_hot = True)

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

    model = get_unetr_model(
        ndim=args.ndim,
        backbone=args.backbone,
        model_type=args.model_type,
        out_channels=args.out_channels,
    )
    if args.checkpoint is not None:
        print("Load pretrained UNETR model from:", args.checkpoint)
        model = torch_em.util.load_model(checkpoint=args.checkpoint, model=model)

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    print(args.mixed_precision)
    trainer = torch_em.default_segmentation_trainer(
        name=args.model_name,
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        learning_rate=args.learning_rate,
        scheduler_kwargs={"mode": "min", "factor": 0.5, "patience": 10},
        mixed_precision=args.mixed_precision,
        log_image_interval=50,
        compile_model=False,
        device=device,
        save_root=args.output_dir,
        optimizer=args.optimizer

    )
    trainer.fit(args.n_iterations)


if __name__ == "__main__":
    parser = configargparse.ArgumentParser()
    parser.add_argument("-c", "--config", is_config_file=True, help="config file path")

    parser.add_argument("--model_name", type=str, help="Name of the trained model")
    parser.add_argument("--sup_input_dir", type=str, help="Path to supervised input data directory")
    parser.add_argument("--raw_key", type=str, help="Dataset key for raw data")
    parser.add_argument("--label_key", type=str, help="Dataset key for labels")
    parser.add_argument("--output_dir", type=str, help="Directory where outputs will be saved")

    parser.add_argument("--ndim", type=int, help="Number of dimensions (2 or 3)")
    parser.add_argument("--backbone", type=str, help="UNETR backbone")
    parser.add_argument("--model_type", type=str, help="Model type (vit_t, vit_b, ...)")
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

    parser.add_argument("--class_id",  type=int,  help="Target class id")
    parser.add_argument("--min_fraction", type=float, default=0.1, help="Minimal fraction for MinForeground sampler")
    parser.add_argument("--p_rej", type=float, default=0.9,  help="p reject for MinForeground sampler")
    parser.add_argument("--groupings_json", type=str, default='groupings.json', help="Json file with label grouppings")
    parser.add_argument("--data_csv", type=str, default='', help="Csv file with division for all target labels")
    parser.add_argument("--optimizer", type=str, default=None, help="Adam, FlashOptim else and if not specified AdamW")
    parser.add_argument("--checkpoint", type=str, default=None, help="Checkpoints path to the model to best.pt")
    parser.add_argument( "--no_mixed_precision", action="store_false", dest="mixed_precision",
        help="Disable mixed precision training",
    )
    parser.set_defaults(mixed_precision=True)

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print("Start training with the following arguments:\n", args)

    train_supervised_unetr(args)

