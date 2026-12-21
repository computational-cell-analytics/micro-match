import os
from pathlib import Path
import numpy as np
import configargparse
import torch
import torch_em
import torch_em.self_training as self_training

from micro_match.dataloaders import get_supervised_loader, get_unsupervised_loader
from micro_match.util import get_paths, get_unet_model, get_unetr_model, get_raw_transform
from supervised_warmup import train_supervised, train_da_supervised
from micro_match.intensity_augmenters import get_mean_teacher_intensity_augmenters
from torch_em.transform import MeanTeacherAugmenters


def train_mean_teacher(args):

    assert args.ndim == 2 or args.ndim == 3, f"Number of dimensions must be 2 or 3, got ndim={args.ndim}"

    raw_transform, clip_max = get_raw_transform(args.backbone)

    transforms = [
        args.boundary_transform,
        args.distance_transform,
        args.affinity_transform,
    ]
    # check if only one transform is enabled
    if sum(transforms) > 1:
        raise ValueError(
            "You must enable none or exactly one of the transforms:\n"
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

    unsup_train_paths = get_paths(args.unsup_input_dir, "train")
    print(f"Found {len(unsup_train_paths)} unsupervised training blocks.")
    unsup_train_loader = get_unsupervised_loader(
        data_paths=unsup_train_paths,
        raw_key=args.raw_key,
        ndim=args.ndim,
        patch_shape=args.patch_shape,
        batch_size=args.batch_size,
        n_samples=args.n_samples_train,
        raw_transform=raw_transform,
    )

    unsup_val_paths = get_paths(args.unsup_input_dir, "val")
    print(f"Found {len(unsup_val_paths)} unsupervised validation blocks.")
    unsup_val_loader = get_unsupervised_loader(
        data_paths=unsup_val_paths,
        raw_key=args.raw_key,
        ndim=args.ndim,
        patch_shape=args.patch_shape,
        batch_size=args.batch_size,
        n_samples=args.n_samples_val,
        raw_transform=raw_transform,
    )

    if args.sup_input_dir is not None:
        sup_train_paths = get_paths(args.sup_input_dir, "train")
        print(f"Found {len(sup_train_paths)} supervised training blocks.")
        sup_train_loader = get_supervised_loader(
            data_paths=sup_train_paths,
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

        sup_val_paths = get_paths(args.sup_input_dir, "val")
        print(f"Found {len(sup_val_paths)} supervised validation blocks.")
        sup_val_loader = get_supervised_loader(
            data_paths=sup_val_paths,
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
    else:
        sup_train_loader = None
        sup_val_loader = None

    if args.backbone is not None:
        model = get_unetr_model(
            ndim=args.ndim,
            backbone=args.backbone,
            model_type=args.model_type,
            decoder=args.decoder,
            out_channels=args.out_channels,
            init_decoder=args.init_decoder,
        )
        if args.checkpoint is not None:
            print("Load pretrained UNETR model from:", args.checkpoint)
            model = torch_em.util.load_model(checkpoint=args.checkpoint, model=model)
        reinit_teacher = False
    else:

        model = get_unet_model(ndim=args.ndim, out_channels=args.out_channels)
        if args.checkpoint is None:
            assert sup_train_paths is not None
            print("Mean teacher training from scratch")
            reinit_teacher = True
        else:
            print("Mean teacher training initialized from source model:", args.checkpoint)
            model = torch_em.util.load_model(checkpoint=args.checkpoint, model=model)
            reinit_teacher = False

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)
    if args.ct_scheduler:
        print(f"Use ct scheduling with {args.ct_warm_up_iterations} warm-up iterations")
        if args.ct_increase:
            print("Increase confidence threshold instead of reducing")
        # calculate epochs from iterations
        if sup_train_loader is not None:
            iterations_per_epoch = min(len(sup_train_loader), len(unsup_train_loader))
        else:
            iterations_per_epoch = len(unsup_train_loader)
        if args.ct_warm_up_iterations is not None:
            warm_up_epochs = int(np.ceil(float(args.ct_warm_up_iterations)
                                         / iterations_per_epoch))
            print(f"Warm up epochs: {warm_up_epochs}")
        else:
            warm_up_epochs = None
        if args.ct_last_step is not None:
            last_step_epoch = int(np.ceil(float(args.ct_last_step)
                                          / iterations_per_epoch))
            print(f"Last ct step epoch: {last_step_epoch}")
        else:
            last_step_epoch = None
        pseudo_labeler = self_training.ScheduledPseudoLabeler(
            confidence_threshold=args.confidence_threshold,
            increase=args.ct_increase,
            patience=args.ct_patience,
            min_ct=args.min_ct,
            max_ct=args.max_ct,
            factor=args.ct_step,
            warm_up_epochs=warm_up_epochs,
            last_step_epoch=last_step_epoch,
            mask_channel=args.mask_channel,
        )
    else:
        pseudo_labeler = self_training.DefaultPseudoLabeler(
            confidence_threshold=args.confidence_threshold, mask_channel=args.mask_channel
        )

    loss = self_training.SelfTrainingLossWithInvertibleAugmentations()
    loss_and_metric = self_training.SelfTrainingLossAndMetricWithInvertibleAugmentations()

    if args.affinity_transform:
        print("Use only intensity augmentations")
        augmenters = get_mean_teacher_intensity_augmenters(ndim=args.ndim, clip_max=clip_max)
    else:
        augmenters = MeanTeacherAugmenters(ndim=args.ndim, clip_max=clip_max)

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    trainer = self_training.MeanTeacherTrainerWithInvertibleAugmentations(
        name=args.model_name,
        model=model,
        optimizer=optimizer,
        lr_scheduler=scheduler,
        pseudo_labeler=pseudo_labeler,
        unsupervised_loss=loss,
        unsupervised_loss_and_metric=loss_and_metric,
        supervised_train_loader=sup_train_loader,
        unsupervised_train_loader=unsup_train_loader,
        supervised_val_loader=sup_val_loader,
        unsupervised_val_loader=unsup_val_loader,
        supervised_loss=loss,
        supervised_loss_and_metric=loss_and_metric,
        logger=self_training.SelfTrainingTensorboardLogger,
        mixed_precision=True,
        log_image_interval=100,
        compile_model=False,
        device=device,
        reinit_teacher=reinit_teacher,
        save_root=args.output_dir,
        augmenter=augmenters,
        separate_backward=args.separate_backward,
    )
    trainer.fit(args.n_iterations)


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
    parser.add_argument(
        "--decoder", type=str, default="unetr", choices=["unetr", "hiera_u"],
        help="Decoder of the UNETR: 'unetr' or 'hiera_u' (HybridUNETR, needs the sam2 backbone)"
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
        "--mask_channel", type=int, default=None, help="Output channel used for the confidence mask"
    )
    parser.add_argument(
        "--separate_backward", action="store_true", default=False,
        help="Backpropagate supervised and unsupervised loss separately to reduce peak memory"
    )
    parser.add_argument("--eval_input_dir", type=str, default=None, help="Path to evaluation input directory")

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    print("Start training with the following arguments:\n", args)

    warmup_ckpt = f"{args.output_dir}/checkpoints/{args.model_name}-warmup/best.pt"

    if args.checkpoint is None and (args.domain_adaptation or args.sup_warm_up_iterations > 0):
        args.checkpoint = warmup_ckpt

    if args.checkpoint is not None and Path(args.checkpoint).exists():
        print(f"Warm-up checkpoint exists: {args.checkpoint}, jump directly to semi-supervised training")

    elif args.domain_adaptation:
        assert args.sup_warm_up_iterations > 0, "Supervised iterations must be greater than 0 for domain adaptation"
        print(f"Start supervised training for {args.sup_warm_up_iterations} iterations...")
        train_da_supervised(args)
        args.checkpoint = warmup_ckpt

    elif not args.domain_adaptation and args.sup_warm_up_iterations > 0:
        print(f"Start supervised warm-up training for {args.sup_warm_up_iterations} iterations...")
        train_supervised(args)
        args.checkpoint = warmup_ckpt

    train_mean_teacher(args)
