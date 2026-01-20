import os

import h5py

import torch

import torch_em.self_training as self_training

from elf.io import open_file

from micro_match.get_models import get_3d_UNETR
from micro_match.augmentation import MicroMatchAugmenters
from micro_match.logger import MicroMatchTensorboardLogger
from micro_match.micro_match_trainer import MicroMatchTrainer
from micro_match.data_loader import get_supervised_loader, get_unsupervised_loader
from micro_match.loss import MicroMatchTrainingLoss, MicroMatchTrainingLossAndMetric


ROOT = "/mnt/vast-nhr/projects/cidas/cca/data"  # TODO: Change this to your target path.


def _create_data_for_micro_match():
    "This function simply fractions existing vEM data for mitochondrion segmentation."
    os.makedirs(os.path.join(ROOT, "for_micro_match"), exist_ok=True)

    # I'll choose MitoEM and Lucchi for domain adaptation.
    from torch_em.data.datasets import electron_microscopy as vem

    # First, let's treat MitoEM as supervised domain.
    train_data_path = vem.mitoem.get_mitoem_paths(
        path=os.path.join(ROOT, "mitoem"), splits="train", samples="human", download=True,
    )[0]
    val_data_path = vem.mitoem.get_mitoem_paths(
        path=os.path.join(ROOT, "mitoem"), splits="val", samples="human", download=True,
    )[0]

    # Let's extract random crops from MitoEM and store them.
    train_raw = open_file(train_data_path)["raw"]
    train_labels = open_file(train_data_path)["labels"]

    # Make smaller crops
    train_raw, train_labels = train_raw[:100, :768, :768], train_labels[:100, :768, :768]

    # Now store them in a smaller crop.
    with h5py.File(os.path.join(ROOT, "for_micro_match", "mitoem_supervised_train.h5"), "w") as f:
        f.create_dataset("raw", data=train_raw, compression="gzip")
        f.create_dataset("labels", data=train_labels, compression="gzip")

    # Same as above for validation.
    val_raw = open_file(val_data_path)["raw"]
    val_labels = open_file(val_data_path)["labels"]

    # Make similar small crops as above for this too.
    val_raw, val_labels = val_raw[:100, :768, :768], val_labels[:100, :768, :768]

    with h5py.File(os.path.join(ROOT, "for_micro_match", "mitoem_supervised_val.h5"), "w") as f:
        f.create_dataset("raw", data=val_raw, compression="gzip")
        f.create_dataset("labels", data=val_labels, compression="gzip")

    # Next, let's treat Lucchi as the unsupervised domain.
    train_data_path = vem.lucchi.get_lucchi_paths(
        path=os.path.join(ROOT, "lucchi"), split="train", download=True,
    )
    val_data_path = vem.lucchi.get_lucchi_paths(
        path=os.path.join(ROOT, "lucchi"), split="test", download=True,
    )

    # Let's extract random crops from MitoEM and store them.
    train_raw = open_file(train_data_path)["raw"][:]
    val_raw = open_file(val_data_path)["raw"][:]

    # Now store the min a smaller crop.
    with h5py.File(os.path.join(ROOT, "for_micro_match", "lucchi_unsupervised_train.h5"), "w") as f:
        f.create_dataset("raw", data=train_raw, compression="gzip")

    with h5py.File(os.path.join(ROOT, "for_micro_match", "lucchi_unsupervised_val.h5"), "w") as f:
        f.create_dataset("raw", data=val_raw, compression="gzip")


def run_training():
    # Other important parameters
    device = "cuda" if torch.cuda.is_available() else "cpu"
    patch_shape = (2, 256, 256)
    batch_size = 1

    # Prepare the unsupervised dataloaders.
    unsupervised_train_loader = get_unsupervised_loader(
        data_paths=[os.path.join(ROOT, "for_micro_match", "lucchi_unsupervised_train.h5")],
        raw_key="raw",
        ndim=3,
        patch_shape=patch_shape,
        batch_size=batch_size,
        n_samples=10,
    )

    unsupervised_val_loader = get_unsupervised_loader(
        data_paths=[os.path.join(ROOT, "for_micro_match", "lucchi_unsupervised_val.h5")],
        raw_key="raw",
        ndim=3,
        patch_shape=patch_shape,
        batch_size=batch_size,
        n_samples=10,
    )

    # Prepare the supervised dataloaders
    supervised_train_loader = get_supervised_loader(
        data_paths=[os.path.join(ROOT, "for_micro_match", "mitoem_supervised_train.h5")],
        raw_key="raw",
        label_key="labels",
        ndim=3,
        patch_shape=patch_shape,
        batch_size=batch_size,
        n_samples=10,
        add_distance_transform=True,
    )

    supervised_val_loader = get_supervised_loader(
        data_paths=[os.path.join(ROOT, "for_micro_match", "mitoem_supervised_train.h5")],
        raw_key="raw",
        label_key="labels",
        ndim=3,
        patch_shape=patch_shape,
        batch_size=batch_size,
        n_samples=10,
        add_distance_transform=True,
    )

    # Get the model.
    model = get_3d_UNETR(backbone="sam2", model_type="hvit_t", out_channels=3)

    # And other important training parameters.
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)
    pseudo_labeler = self_training.DefaultPseudoLabeler(confidence_threshold=0.9)
    loss = MicroMatchTrainingLoss()
    loss_and_metric = MicroMatchTrainingLossAndMetric()
    augmenters = MicroMatchAugmenters(ndim=3)

    # And the trainer
    trainer = MicroMatchTrainer(
        name="mito_model",
        model=model,
        optimizer=optimizer,
        lr_scheduler=scheduler,
        pseudo_labeler=pseudo_labeler,
        unsupervised_loss=loss,
        unsupervised_loss_and_metric=loss_and_metric,
        supervised_train_loader=supervised_train_loader,
        unsupervised_train_loader=unsupervised_train_loader,
        supervised_val_loader=supervised_val_loader,
        unsupervised_val_loader=unsupervised_val_loader,
        supervised_loss=loss,
        supervised_loss_and_metric=loss_and_metric,
        logger=MicroMatchTensorboardLogger,
        mixed_precision=True,
        log_image_interval=100,
        compile_model=False,
        device=device,
        reinit_teacher=False,
        save_root=None,
        augmenter=augmenters,
        complementary_dropout=False,
    )

    trainer.fit(int(1e4))


def main():
    # _create_data_for_micro_match()
    run_training()


if __name__ == "__main__":
    main()
