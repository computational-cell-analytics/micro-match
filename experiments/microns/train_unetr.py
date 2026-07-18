import configargparse
from glob import glob
import os
import torch
import torch_em

from dataloaders import get_supervised_loader
from micro_match.util import get_unetr_model, get_raw_transform

from util import instance_to_foreground

def train_supervised_unetr(args):

    assert args.ndim == 2 or args.ndim == 3, f"Number of dimensions must be 2 or 3, got ndim={args.ndim}"

    raw_transform, _ = get_raw_transform(args.backbone)
    pre_label_transform = instance_to_foreground
    sampler = torch_em.data.sampler.MinForegroundSampler(min_fraction=args.min_fraction, p_reject=0.9)

    sup_train_paths = glob(os.path.join(args.sup_input_dir, "train", "*.h5"))

    print(f"Found {len(sup_train_paths)} supervised training blocks.")
    train_loader = get_supervised_loader(
        data_paths=sup_train_paths,
        raw_key=args.raw_key,
        label_key=args.label_key,
        ndim=args.ndim,
        patch_shape=args.patch_shape,
        batch_size=args.batch_size,
        n_samples=args.n_samples_train,
        sampler=sampler,
        raw_transform=raw_transform,
        pre_label_transform=pre_label_transform,
    )

    sup_val_paths = glob(os.path.join(args.sup_input_dir, "val", "*.h5"))

    print(f"Found {len(sup_val_paths)} supervised validation blocks.")
    val_loader = get_supervised_loader(
        data_paths=sup_val_paths,
        raw_key=args.raw_key,
        label_key=args.label_key,
        ndim=args.ndim,
        patch_shape=args.patch_shape,
        batch_size=args.batch_size,
        n_samples=args.n_samples_val,
        sampler=sampler,
        raw_transform=raw_transform,
        pre_label_transform=pre_label_transform,
    )

    model = get_unetr_model(
        ndim=args.ndim,
        backbone=args.backbone,
        model_type=args.model_type,
        out_channels=args.out_channels,
    )

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    trainer = torch_em.default_segmentation_trainer(
        name=args.model_name,
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        learning_rate=args.learning_rate,
        scheduler_kwargs={"mode": "min", "factor": args.scheduler_factor, "patience": 10},
        mixed_precision=True,
        log_image_interval=50,
        compile_model=False,
        device=device,
        save_root=args.output_dir,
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

    parser.add_argument("--patch_shape", type=int, nargs=3, help="Patch shape as three integers")
    parser.add_argument("--batch_size", type=int, help="Training batch size")
    parser.add_argument("--n_iterations", type=int, help="Number of iterations")
    parser.add_argument("--n_samples_train", type=int, default=None, help="Number of training samples")
    parser.add_argument("--n_samples_val", type=int, default=None, help="Number of validation samples")
    parser.add_argument("--learning_rate", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--scheduler_factor", type=float, default=0.9, help="LR scheduler factor")
    parser.add_argument("--min_fraction", type=float, default=0.01, help="Minimal fraction of fg labels on crop. p_reject = 0.9")

    args, unknown = parser.parse_known_args()

    print("Ignored:", unknown)

    os.makedirs(args.output_dir, exist_ok=True)

    print("Start training with the following arguments:\n", args)

    train_supervised_unetr(args)
