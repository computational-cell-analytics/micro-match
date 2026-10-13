import json

import configargparse
from glob import glob
import os
import torch
import torch_em
from torch_em.transform import BoundaryTransform

from get_loaders_cellmap import get_supervised_loader
from micro_match.util import get_unetr_model, get_raw_transform

from utils import GroupLabels, prepare_data_paths, get_stratification_col, resize_crop

def train_supervised_unetr(args):

    assert args.ndim == 2 or args.ndim == 3, f"Number of dimensions must be 2 or 3, got ndim={args.ndim}"

    raw_transform, _ = get_raw_transform(args.backbone)

    rescale_transform = resize_crop if args.rescale_transform else None
    target_spacing = tuple(args.target_spacing) if args.target_spacing else None

    sup_train_paths = prepare_data_paths(args.sup_input_dir, args.data_csv, args.class_id, "train")
    dataset_list_train = get_stratification_col(args.stratify_col, args.data_csv, sup_train_paths)

    with open(args.groupings_json) as f:
        grouping_dict = json.load(f)
        grouping_dict = {int(key): value for key, value in grouping_dict.items()}

    sampler = torch_em.data.sampler.MinForegroundSampler(min_fraction = args.min_fraction, p_reject = args.p_rej)

    if args.add_boundary_transform:
        pre_label_transform = GroupLabels(grouping_dict, [args.class_id], one_hot=True)
        label_transform = BoundaryTransform(add_binary_target = True, ndim = args.ndim)
    else:
        pre_label_transform = GroupLabels(grouping_dict, [args.class_id], one_hot = True)
        label_transform = None

    orig_spacing_list_train =  [tuple(args.orig_spacing)
                                if args.orig_spacing
                                else None] * len(sup_train_paths)

    train_loader = get_supervised_loader(
        data_paths=sup_train_paths,
        raw_key=args.raw_key,
        label_key=args.label_key,
        ndim=args.ndim,
        patch_shape=tuple(args.patch_shape),
        batch_size=args.batch_size,
        n_samples=args.n_samples_train,
        raw_transform=raw_transform,
        stratify=dataset_list_train,
        sampler=sampler,
        pre_label_transform=pre_label_transform,
        label_transform=label_transform,

        orig_spacing_list=orig_spacing_list_train,
        rescale_transform=rescale_transform,
        target_spacing=target_spacing
    )


    sup_val_paths = prepare_data_paths(args.sup_input_dir, args.data_csv, args.class_id, "val")
    dataset_list_val = get_stratification_col(stratify_col = args.stratify_col,
                                              data_csv_path = args.data_csv,
                                              paths = sup_val_paths
                                              )
    orig_spacing_list_val = [tuple(args.orig_spacing)
                               if args.orig_spacing
                               else None] * len(sup_val_paths)

    val_loader = get_supervised_loader(
        data_paths=sup_val_paths,
        raw_key=args.raw_key,
        label_key=args.label_key,
        ndim=args.ndim,
        patch_shape=tuple(args.patch_shape),
        batch_size=args.batch_size,
        n_samples=args.n_samples_val,
        stratify=dataset_list_val,
        raw_transform=raw_transform,
        sampler=sampler,
        pre_label_transform=pre_label_transform,
        label_transform=label_transform,

        orig_spacing_list=orig_spacing_list_val,
        rescale_transform=rescale_transform,
        target_spacing=target_spacing
    )


    print(f"Found {len(sup_val_paths)} supervised validation blocks.")
    print(f"Found {len(val_loader)} supervised validation batches.")
    print(f"Found {len(sup_train_paths)} supervised train blocks.")
    print(f"Found {len(train_loader)} supervised train batches.")

    model = get_unetr_model(
        ndim=args.ndim,
        backbone=args.backbone,
        model_type=args.model_type,
        out_channels=args.out_channels,
        init_decoder = args.init_decoder
    )

    if args.checkpoint is not None:
        print("Load pretrained UNETR model from:", args.checkpoint)
        model = torch_em.util.load_model(checkpoint=args.checkpoint, model=model)

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    if args.optimizer == "FlashAdamW":
        mixed_precision=True
    else:
        mixed_precision = True

    print('Train with mixed presicion: ',mixed_precision)

    trainer = torch_em.default_segmentation_trainer(
        name=args.model_name,
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        learning_rate=args.learning_rate,
        scheduler_kwargs={"mode": "min", "factor": args.scheduler_factor, "patience": 10},
        mixed_precision=mixed_precision,
        log_image_interval=50,
        compile_model=False,
        device=device,
        save_root=args.output_dir,
        # optimizer=args.optimizer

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
        "--init_decoder", action="store_true", default=False, help="Init model decoder. Cam be initilazed in SAM2 microSAM2 models"
    )
    parser.add_argument("--patch_shape", type=int, nargs=3, help="Patch shape as three integers")
    parser.add_argument("--batch_size", type=int, help="Training batch size")
    parser.add_argument("--n_iterations", type=int, help="Number of iterations")

    parser.add_argument("--scheduler_factor", type=float, default=0.5, help="Factor value for scheduler")

    parser.add_argument("--n_samples_train", type=int, default=None, help="Number of training samples")
    parser.add_argument("--n_samples_val", type=int, default=None, help="Number of validation samples")
    parser.add_argument("--stratify_col", type=str, default=None, help="Column in csv file, containing values for stratified split.")
    parser.add_argument("--learning_rate", type=float, default=1e-4, help="Learning rate")

    parser.add_argument("--class_id",  type=int,  help="Target class id")
    parser.add_argument("--min_fraction", type=float, default=0.1, help="Minimal fraction for MinForeground sampler")
    parser.add_argument("--p_rej", type=float, default=0.9,  help="p reject for MinForeground sampler")
    parser.add_argument("--groupings_json", type=str, default='groupings.json', help="Json file with label grouppings")
    parser.add_argument("--data_csv", type=str, default='', help="Csv file with division for all target labels")
    parser.add_argument("--optimizer", type=str, default=None, help="Adam, FlashOptim else and if not specified AdamW")
    parser.add_argument("--checkpoint", type=str, default=None, help="Checkpoints path to the model to best.pt")

    parser.add_argument("--orig_spacing", type=int, nargs=3, default=None, help="Original data scaling in voxels (4,4,4)")
    parser.add_argument("--target_spacing", type=int, nargs=3, default=None, help="Target data scaling in voxels (2,4,4) to reshape")
    parser.add_argument(
        "--rescale_transform", action="store_true", default=False, help="Use rescaling from original spacing to the target"
    )

    args, unknown = parser.parse_known_args()

    print("Ignored:", unknown)

    os.makedirs(args.output_dir, exist_ok=True)

    print("Start training with the following arguments:\n", args)

    train_supervised_unetr(args)

