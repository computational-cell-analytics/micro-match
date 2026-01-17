import os
from glob import glob
import configargparse
import torch
import torch_em
import torch_em.self_training as self_training
from torchvision import transforms

from micro_match.data_loader import get_supervised_loader
from micro_match.get_models import get_UNET_model


def intensity_augmentations(p: float = 0.75) -> callable:
    """The weak augmentations used in the unsupervised data loader.

    Args:
        p: The probability for applying one of the augmentations.

    Returns:
        The transformation function applying the augmentation.
    """
    norm = torch_em.transform.raw.standardize
    aug = transforms.Compose([
        norm,
        transforms.RandomApply([torch_em.transform.raw.GaussianBlur(sigma=(0.1, 1.0))], p=p),
        transforms.RandomApply([torch_em.transform.raw.AdditiveGaussianNoise(
            scale=(0, 0.1), clip_kwargs=False)], p=p
        ),
    ])
    return torch_em.transform.raw.get_raw_transform(normalizer=norm, augmentation1=aug)


def get_unsupervised_loader(data_paths, raw_key, ndim, patch_shape, batch_size, n_samples):

    raw_transform = torch_em.transform.get_raw_transform()  # Standardization

    augmentations = (intensity_augmentations(), intensity_augmentations())
    datasets = [
        torch_em.data.RawDataset(
            path,
            raw_key,
            patch_shape,
            raw_transform,
            transform=None,
            n_samples=n_samples,
            ndim=ndim,
            augmentations=augmentations,
        )
        for path in data_paths
    ]
    ds = torch.utils.data.ConcatDataset(datasets)

    num_workers = 4 * batch_size
    loader = torch_em.segmentation.get_data_loader(
        ds, batch_size=batch_size, num_workers=num_workers, shuffle=True
    )
    return loader


def train_mean_teacher(args):

    assert args.ndim == 2 or args.ndim == 3, f"Number of dimensions must be 2 or 3, got ndim={args.ndim}"

    unsup_train_paths = glob(os.path.join(args.unsup_input_dir, "train", "*.n5"))
    unsup_train_loader = get_unsupervised_loader(
        data_paths=unsup_train_paths,
        raw_key=args.raw_key,
        ndim=args.ndim,
        patch_shape=args.patch_shape,
        batch_size=args.batch_size,
        n_samples=args.n_samples_train
    )

    unsup_val_paths = glob(os.path.join(args.unsup_input_dir, "val", "*.n5"))
    unsup_val_loader = get_unsupervised_loader(
        data_paths=unsup_val_paths,
        raw_key=args.raw_key,
        ndim=args.ndim,
        patch_shape=args.patch_shape,
        batch_size=args.batch_size,
        n_samples=args.n_samples_train
    )

    sup_train_paths = glob(os.path.join(args.sup_input_dir, "train", "*.n5"))
    sup_train_loader = get_supervised_loader(
        data_paths=sup_train_paths,
        raw_key=args.raw_key,
        label_key=args.label_key,
        ndim=args.ndim,
        patch_shape=args.patch_shape,
        batch_size=args.batch_size,
        n_samples=args.n_samples_train,
        add_distance_transform=True,
    )

    sup_val_paths = glob(os.path.join(args.sup_input_dir, "val", "*.n5"))
    sup_val_loader = get_supervised_loader(
        data_paths=sup_val_paths,
        raw_key=args.raw_key,
        label_key=args.label_key,
        ndim=args.ndim,
        patch_shape=args.patch_shape,
        batch_size=args.batch_size,
        n_samples=args.n_samples_val,
        add_distance_transform=True,
    )

    for x1, x2 in unsup_train_loader:
        print(x1.shape, x2.shape)
        break

    model = get_UNET_model(ndim=args.ndim, out_channels=3)
    if args.checkpoint is None:
        # training from scratch only makes sense if we have supervised training data
        # that's why we have the assertion here.
        assert sup_train_paths is not None
        print("Mean teacher training from scratch")
        reinit_teacher = True
    else:
        print("Mean teacher training initialized from source model:", args.checkpoint)
        # if checkpoint_path or os.path.exists(os.path.join(SAVE_DIR, "checkpoints", experiment_name, "best.pt")):
        #     model = torch_em.util.load_model(checkpoint=checkpoint_path, device=device)
        model = torch_em.util.load_model(checkpoint=args.checkpoint, model_architecture=model)
        reinit_teacher = False

    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)
    pseudo_labeler = self_training.DefaultPseudoLabeler(confidence_threshold=0.9)

    loss = self_training.DefaultSelfTrainingLoss()
    loss_and_metric = self_training.DefaultSelfTrainingLossAndMetric()

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    trainer = self_training.MeanTeacherTrainer(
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
    )
    trainer.fit(args.n_iterations)


if __name__ == "__main__":
    parser = configargparse.ArgumentParser()
    parser.add_argument("-c", "--config", is_config_file=True, help="config file path")

    parser.add_argument("--model_name", type=str, help="Name of the trained model")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to source model checkpoint")
    parser.add_argument("--unsup_input_dir", type=str, help="Path to unsupervised input data directory")
    parser.add_argument("--sup_input_dir", type=str, help="Path to supervised input data directory")
    parser.add_argument("--raw_key", type=str, help="Dataset key for raw data")
    parser.add_argument("--label_key", type=str, help="Dataset key for labels")
    parser.add_argument("--output_dir", type=str, help="Directory where outputs will be saved")

    parser.add_argument("--ndim", type=int, help="Number of dimensions (2 or 3)")
    parser.add_argument("--patch_shape", type=int, nargs=3, help="Patch shape as three integers")
    parser.add_argument("--batch_size", type=int, help="Training batch size")
    parser.add_argument("--n_iterations", type=int, help="Number of iterations")
    parser.add_argument("--learning_rate", type=int, default=1e-4, help="Learning rate")
    parser.add_argument("--n_samples_train", type=int, help="Number of training samples")
    parser.add_argument("--n_samples_val", type=int, help="Number of validation samples")

    args = parser.parse_args()

    train_mean_teacher(args)

