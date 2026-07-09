"""
Test ScheduledPseudoLabeler with mask_channel=0.

Trains a Mean Teacher model on CREMI for 5 epochs with affinity output
(out_channels=3). The confidence threshold is applied only to channel 0
(z-affinities) and broadcast across all channels.

TensorBoard logs are written to development/test_outputs/test_mask_channel/logs/.
View with:
    tensorboard --logdir development/test_outputs/test_mask_channel/logs/

Run from repo root:
    python development/test_mask_channel.py
"""
import os
import sys

import numpy as np
import torch
import torch_em
import torch_em.self_training as self_training

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments", "cremi"))

from micro_match.dataloaders import get_supervised_loader, get_unsupervised_loader
from micro_match.util import get_unet_model
from intensity_augmenters import get_mean_teacher_intensity_augmenters

SUP_INPUT_DIR = (
    "/mnt/lustre-rzg/workspaces/ws/nim00020"
    "/u19382-micromatch-data/cremi/train_data/supervised"
)
UNSUP_INPUT_DIR = (
    "/mnt/lustre-rzg/workspaces/ws/nim00020"
    "/u19382-micromatch-data/cremi/train_data/unsupervised"
)
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "test_outputs", "test_mask_channel")

N_SAMPLES_TRAIN = 10
N_SAMPLES_VAL = 5
BATCH_SIZE = 1
PATCH_SHAPE = [24, 256, 256]
N_EPOCHS = 5


def main():
    from glob import glob

    sup_train_paths = glob(os.path.join(SUP_INPUT_DIR, "train", "*.n5"))
    sup_val_paths = glob(os.path.join(SUP_INPUT_DIR, "val", "*.n5"))
    # Use one block only: get_unsupervised_loader divides n_samples across all blocks,
    # so with 69 blocks and n_samples=10 each block gets 0 samples.
    unsup_train_paths = glob(os.path.join(UNSUP_INPUT_DIR, "train", "*.n5"))[:1]
    unsup_val_paths = glob(os.path.join(UNSUP_INPUT_DIR, "val", "*.n5"))[:1]

    print(f"Supervised train: {len(sup_train_paths)} blocks")
    print(f"Supervised val:   {len(sup_val_paths)} blocks")
    print(f"Unsupervised train: {len(unsup_train_paths)} blocks")
    print(f"Unsupervised val:   {len(unsup_val_paths)} blocks")

    sup_train_loader = get_supervised_loader(
        data_paths=sup_train_paths,
        raw_key="raw",
        label_key="labels/neurons",
        ndim=3,
        patch_shape=PATCH_SHAPE,
        batch_size=BATCH_SIZE,
        n_samples=N_SAMPLES_TRAIN,
        add_affinity_transform=True,
    )
    sup_val_loader = get_supervised_loader(
        data_paths=sup_val_paths,
        raw_key="raw",
        label_key="labels/neurons",
        ndim=3,
        patch_shape=PATCH_SHAPE,
        batch_size=BATCH_SIZE,
        n_samples=N_SAMPLES_VAL,
        add_affinity_transform=True,
    )
    unsup_train_loader = get_unsupervised_loader(
        data_paths=unsup_train_paths,
        raw_key="raw",
        ndim=3,
        patch_shape=PATCH_SHAPE,
        batch_size=BATCH_SIZE,
        n_samples=N_SAMPLES_TRAIN,
    )
    unsup_val_loader = get_unsupervised_loader(
        data_paths=unsup_val_paths,
        raw_key="raw",
        ndim=3,
        patch_shape=PATCH_SHAPE,
        batch_size=BATCH_SIZE,
        n_samples=N_SAMPLES_VAL,
    )

    model = get_unet_model(ndim=3, out_channels=3)

    # epoch length = min(sup, unsup) samples per train pass
    epoch_length = min(N_SAMPLES_TRAIN, N_SAMPLES_TRAIN)
    n_iterations = N_EPOCHS * epoch_length
    print(f"\nTraining for {N_EPOCHS} epochs = {n_iterations} iterations")

    # ScheduledPseudoLabeler with mask_channel=0:
    # confidence threshold is applied only to the z-affinity channel (ch 0)
    # and the resulting mask is broadcast to all 3 affinity channels
    pseudo_labeler = self_training.ScheduledPseudoLabeler(
        confidence_threshold=0.5,
        increase=True,
        min_ct=0.5,
        max_ct=0.9,
        factor=0.05,
        last_step_epoch=n_iterations // epoch_length,
        threshold_from_both_sides=True,
        mask_channel=0,
    )

    loss = self_training.SelfTrainingLossWithInvertibleAugmentations()
    loss_and_metric = self_training.SelfTrainingLossAndMetricWithInvertibleAugmentations()
    augmenters = get_mean_teacher_intensity_augmenters(ndim=3)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    print(f"Device: {device}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    trainer = self_training.MeanTeacherTrainerWithInvertibleAugmentations(
        name="test-mask-channel",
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
        log_image_interval=10,
        compile_model=False,
        device=device,
        reinit_teacher=True,
        save_root=OUTPUT_DIR,
        augmenter=augmenters,
    )

    trainer.fit(n_iterations)

    print(f"\nDone. TensorBoard logs: {OUTPUT_DIR}/logs/test-mask-channel/")
    print(f"View with: tensorboard --logdir {OUTPUT_DIR}/logs/")


if __name__ == "__main__":
    main()
