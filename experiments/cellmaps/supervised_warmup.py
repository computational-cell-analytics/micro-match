import json
import torch_em
from utils import GroupLabels, prepare_data_paths, get_stratification_col
from get_loaders_cellmap import get_supervised_loader
from micro_match.util import get_unet_model, get_unetr_model, get_raw_transform

def train_supervised(args):

    assert args.ndim == 2 or args.ndim == 3, f"Number of dimensions must be 2 or 3, got ndim={args.ndim}"

    raw_transform, clip_max = get_raw_transform(args.backbone)

    sup_train_paths = prepare_data_paths(args.sup_input_dir, args.data_csv, args.class_id, "train")
    dataset_list_train = get_stratification_col(args.stratify_col, args.data_csv, sup_train_paths)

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
        n_samples=args.n_samples_train_sup,
        stratify=dataset_list_train,
        raw_transform=raw_transform,
        sampler=sampler,
        pre_label_transform=pre_label_transform
    )

    # sup_val_paths = glob(os.path.join(args.sup_input_dir, "val", "*"))
    sup_val_paths = prepare_data_paths(args.sup_input_dir, args.data_csv, args.class_id, "val")
    dataset_list_val = get_stratification_col(args.stratify_col, args.data_csv, sup_val_paths)
    print(f"Found {len(sup_val_paths)} supervised validation blocks.")

    val_loader = get_supervised_loader(
        data_paths=sup_val_paths,
        raw_key=args.raw_key,
        label_key=args.label_key,
        ndim=args.ndim,
        patch_shape=args.patch_shape,
        batch_size=args.batch_size,
        n_samples=args.n_samples_val_sup,
        stratify=dataset_list_val,
        raw_transform=raw_transform,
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

    if args.sup_warm_up_iterations:
        trainer.fit(iterations = args.sup_warm_up_iterations)
    elif args.sup_warm_up_epochs:
        trainer.fit(epochs = args.sup_warm_up_epochs)
