import torch

import torch_em
from torch_em.model.unetr import UNETR2D
from torch_em.data.datasets import get_lucchi_loader

from micro_sam.training.util import identity

from micro_match.get_models import get_micro_sam2_model


def _dummy_runner():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Get the 3d UNETR model
    model = get_micro_sam2_model()
    model.to(device)

    # Try on a dummy output.
    dummy_tensor = torch.zeros((1, 1, 8, 256, 256)).to(device)
    out = model(dummy_tensor)

    print(out.shape)


def train_lucchi_3d():
    # Get stuff for training a model.
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Get the 3d UNETR model
    model = get_micro_sam2_model(out_channels=1)
    model.to(device)

    # Get dataloaders
    path = "/mnt/vast-nhr/projects/cidas/cca/data/lucchi"
    train_loader = get_lucchi_loader(
        path, batch_size=1, patch_shape=(8, 256, 256), split="train", raw_transform=identity,
    )
    val_loader = get_lucchi_loader(
        path, batch_size=1, patch_shape=(8, 256, 256), split="test", raw_transform=identity,
    )

    # Prepare the trainer for the segmentation task
    trainer = torch_em.default_segmentation_trainer(
        name="sam2unetr",
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        learning_rate=1e-5,
        log_image_interval=10,
        compile_model=False,
        scheduler_kwargs={"mode": "min", "factor": 0.9, "patience": 10},
        mixed_precision=True,
        device=device,
    )
    trainer.fit(iterations=int(1e3))


def train_lucchi_2d():
    # Get stuff for training a model.
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Get the 3d UNETR model
    model = UNETR2D(
        encoder="hvit_b",
        backbone="sam2",
        out_channels=1,
        img_size=1024,
        final_activation="Sigmoid",
        use_strip_pooling=False,
        use_skip_connection=False,
        embed_dim=256,
    )
    model.to(device)

    # Get dataloaders
    path = "/mnt/vast-nhr/projects/cidas/cca/data/lucchi"
    train_loader = get_lucchi_loader(
        path, batch_size=1, patch_shape=(1, 512, 512), ndim=2, split="train", raw_transform=identity,
    )
    val_loader = get_lucchi_loader(
        path, batch_size=1, patch_shape=(1, 512, 512), ndim=2, split="test", raw_transform=identity,
    )

    # Prepare the trainer for the segmentation task
    trainer = torch_em.default_segmentation_trainer(
        name="sam2unetr",
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        learning_rate=1e-5,
        log_image_interval=10,
        compile_model=False,
        scheduler_kwargs={"mode": "min", "factor": 0.9, "patience": 10},
        mixed_precision=True,
        device=device,
    )
    trainer.fit(iterations=int(1e3))


def main():
    # _dummy_runner()
    # train_lucchi_3d()
    train_lucchi_2d()


if __name__ == "__main__":
    main()
