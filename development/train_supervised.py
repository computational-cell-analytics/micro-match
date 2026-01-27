import os

import torch

import torch_em
from torch_em.data import datasets, MinInstanceSampler

from micro_sam.training.util import identity


ROOT = "/mnt/vast-nhr/projects/cidas/cca/data"  # TODO: Change this to your target path.


def get_dataloaders(ndim):
    if ndim == 2:
        patch_shape = (1, 512, 512)
    elif ndim == 3:
        patch_shape = (4, 512, 512)
    else:
        raise ValueError

    # Get Lucchi dataloaders
    train_loader = datasets.get_lucchi_loader(
        path=os.path.join(ROOT, "lucchi"),
        ndim=ndim,
        patch_shape=patch_shape,
        split="train",
        batch_size=1,
        raw_transform=identity,
        sampler=MinInstanceSampler(),
    )

    val_loader = datasets.get_lucchi_loader(
        path=os.path.join(ROOT, "lucchi"),
        ndim=ndim,
        patch_shape=patch_shape,
        split="test",
        batch_size=1,
        raw_transform=identity,
        sampler=MinInstanceSampler(),
    )

    return train_loader, val_loader


def train_supervised_unetr(ndim, backbone, model_type):
    # Other important parameters
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Get the dataloaders
    train_loader, val_loader = get_dataloaders(ndim)

    # Get the models
    from micro_match.util import get_unetr_model
    model = get_unetr_model(ndim=ndim, backbone=backbone, model_type=model_type, out_channels=1)
    model.to(device)

    # Prepare the trainer
    trainer = torch_em.default_segmentation_trainer(
        name=f"lucchi_{backbone}_{model_type}",
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        learning_rate=1e-5,
        mixed_precision=True,
        compile_model=False,
        save_root="/mnt/vast-nhr/projects/cidas/cca/experiments/micro_match/debug-encoders-supervised",
        log_image_interval=50,
    )
    trainer.fit(int(1e4))


def main(args):
    # Observations (AA):
    # Nomenclature below goes as: <METHOD> (<WITH(/OUT) MICRO-SAM DECODER INIT>) - <STATUS> (<QUALITATIVE RANK>)

    # 2d:
    # - SAM (w/o decoder) - works pretty good (3rd)
    # - SAM2 (w/o decoder) - works pretty good (2nd)
    # - SAM3 (w/o decoder) - works pretty good (1st)  # NOTE: Storing checkpoint via trainers has some issues atm.
    # - DINOv2 (w/o decoder) - works good (5th)
    # - DINOv3 (w/o decoder) - works good (4th)

    # NOTE: Tried above with decoder initialization as well (only with SAM x MicroSAM) - the convergence is quite nice.

    # 3d:
    # - SAM - works pretty good (1st)
    # - SAM2 - works pretty good (2nd)
    # - SAM3 - works pretty good (3rd)  # NOTE: Same as above. I'll fix it.
    # - DINOv2 - works okayish (5th)
    # - DINOv3 - works okay (4th)

    train_supervised_unetr(
        ndim=args.ndim,
        backbone=args.backbone,
        model_type=args.model_type,
    )


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--ndim", type=int, required=True)
    parser.add_argument("-m", "--model_type", type=str, default=None)
    parser.add_argument("-b", "--backbone", type=str, required=True)
    args = parser.parse_args()
    main(args)
