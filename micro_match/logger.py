import os

import torch_em

from torchvision.utils import make_grid
from torch.utils.tensorboard import SummaryWriter


class MicroMatchTensorboardLogger(torch_em.trainer.logger_base.TorchEmLogger):
    """Logger for self-training via `torch_em.self_training.FixMatch` or `torch_em.self_training.MeanTeacher`.

    Args:
        trainer: The instantiated trainer class.
        save_root: The root directory for saving the checkpoints and logs.
    """

    def __init__(self, trainer, save_root, **unused_kwargs):
        super().__init__(trainer, save_root)
        self.my_root = save_root
        self.log_dir = (
            f"./logs/{trainer.name}"
            if self.my_root is None
            else os.path.join(self.my_root, "logs", trainer.name)
        )
        os.makedirs(self.log_dir, exist_ok=True)

        self.tb = SummaryWriter(self.log_dir)
        self.log_image_interval = trainer.log_image_interval

    def _add_supervised_images(self, step, name, x, y, pred):
        if x.ndim == 5:
            assert y.ndim == pred.ndim == 5
            zindex = x.shape[2] // 2
            x, y, pred = x[:, :, zindex], y[:, :, zindex], pred[:, :, zindex]

        grid = make_grid(
            [torch_em.transform.raw.normalize(x[0]), y[0, 0:1], pred[0, 0:1]], padding=8
        )
        self.tb.add_image(
            tag=f"{name}/supervised/input-labels-prediction",
            img_tensor=grid,
            global_step=step,
        )

    def _add_unsupervised_images(
        self, step, name, x_w, x_s1, x_s2, pred_s1, pred_s2, pseudo_labels, label_filter
    ):
        if x_w.ndim == 5:
            assert (
                x_s1.ndim
                == x_s2.ndim
                == pred_s1.ndim
                == pred_s2.ndim
                == pseudo_labels.ndim
                == 5
            )
            zindex = x_w.shape[2] // 2
            x_w, x_s1, x_s2 = x_w[:, :, zindex], x_s1[:, :, zindex], x_s2[:, :, zindex]
            pred_s1, pred_s2 = pred_s1[:, :, zindex], pred_s2[:, :, zindex]
            pseudo_labels = pseudo_labels[:, :, zindex]
            if label_filter is not None:
                assert label_filter.ndim == 5
                label_filter = label_filter[:, :, zindex]

        images = [
            torch_em.transform.raw.normalize(x_w[0]),
            torch_em.transform.raw.normalize(x_s1[0]),
            torch_em.transform.raw.normalize(x_s2[0]),
            pseudo_labels[0, 0:1],
            pred_s1[0, 0:1],
            pred_s2[0, 0:1],
        ]
        im_name = (
            f"{name}/unsupervised/aug_w-aug_s1-aug_s2-pseudolabels-pred_s1-pred_s2"
        )
        if label_filter is not None:
            images.append(label_filter[0, 0:1])
            name += "-labelfilter"
        grid = make_grid(images, nrow=3, padding=8)
        self.tb.add_image(tag=im_name, img_tensor=grid, global_step=step)

    def log_combined_loss(self, step, loss, supervised_loss, unsupervised_loss):
        """@private"""
        self.tb.add_scalar(
            tag="training/combined_loss", scalar_value=loss, global_step=step
        )
        self.tb.add_scalar(
            tag="training/supervised_loss", scalar_value=supervised_loss, global_step=step
        )
        self.tb.add_scalar(
            tag="training/unsupervised_loss", scalar_value=unsupervised_loss, global_step=step
        )

    def log_lr(self, step, lr):
        """@private"""
        self.tb.add_scalar(tag="training/learning_rate", scalar_value=lr, global_step=step)

    def log_train_supervised(self, step, loss, x, y, pred):
        """@private"""
        self.tb.add_scalar(
            tag="training/supervised/loss", scalar_value=loss, global_step=step
        )
        if step % self.log_image_interval == 0:
            self._add_supervised_images(step, "training", x, y, pred)

    def log_validation_supervised(self, step, metric, loss, x, y, pred):
        """@private"""
        self.tb.add_scalar(
            tag="validation/supervised/loss", scalar_value=loss, global_step=step
        )
        self.tb.add_scalar(
            tag="validation/supervised/metric", scalar_value=metric, global_step=step
        )
        self._add_supervised_images(step, "validation", x, y, pred)

    def log_train_unsupervised(
        self,
        step,
        loss,
        x_w,
        x_s1,
        x_s2,
        pred_s1,
        pred_s2,
        pseudo_labels,
        label_filter=None,
    ):
        """@private"""
        self.tb.add_scalar(
            tag="training/unsupervised/loss", scalar_value=loss, global_step=step
        )
        if step % self.log_image_interval == 0:
            self._add_unsupervised_images(
                step,
                "training",
                x_w,
                x_s1,
                x_s2,
                pred_s1,
                pred_s2,
                pseudo_labels,
                label_filter,
            )

    def log_validation_unsupervised(
        self,
        step,
        metric,
        loss,
        x_w,
        x_s1,
        x_s2,
        pred_s1,
        pred_s2,
        pseudo_labels,
        label_filter=None,
    ):
        """@private"""
        self.tb.add_scalar(
            tag="validation/unsupervised/loss", scalar_value=loss, global_step=step
        )
        self.tb.add_scalar(
            tag="validation/unsupervised/metric", scalar_value=metric, global_step=step
        )
        self._add_unsupervised_images(
            step,
            "validation",
            x_w,
            x_s1,
            x_s2,
            pred_s1,
            pred_s2,
            pseudo_labels,
            label_filter,
        )

    def log_validation(
        self, step, metric, loss, xt, xt1, xt2, y, z, gt, samples, gt_metric=None
    ):
        """@private"""
        self.tb.add_scalar(tag="validation/loss", scalar_value=loss, global_step=step)
        self.tb.add_scalar(
            tag="validation/metric", scalar_value=metric, global_step=step
        )
        if gt_metric is not None:
            self.tb.add_scalar(
                tag="validation/gt_metric", scalar_value=gt_metric, global_step=step
            )

    def log_ct(self, step, ct):
        self.tb.add_scalar(
            tag="training/confidence_threshold", scalar_value=ct, global_step=step
        )

    # LOG AUGMENTATIONS FOR DEBUGGING ###
    def _add_augmented_images(
        self, step, name, x_u, pseudo_labels_inv, pred_s1_inv, pred_s2_inv
    ):
        if x_u.ndim == 5:
            assert (
                pseudo_labels_inv.ndim
                == pred_s1_inv.ndim
                == pred_s2_inv.ndim
                == 5
            )
            zindex = x_u.shape[2] // 2
            x_u = x_u[:, :, zindex]
            pred_s1_inv, pred_s2_inv = pred_s1_inv[:, :, zindex], pred_s2_inv[:, :, zindex]
            pseudo_labels_inv = pseudo_labels_inv[:, :, zindex]

        images = [
            torch_em.transform.raw.normalize(x_u[0]),
            pseudo_labels_inv[0, 0:1],
            pred_s1_inv[0, 0:1],
            pred_s2_inv[0, 0:1],
        ]
        im_name = (
            f"{name}/unsupervised/x_u-pseudolabels_inv-pred_s1_inv-pred_s2_inv"
        )
        grid = make_grid(images, nrow=4, padding=8)
        self.tb.add_image(tag=im_name, img_tensor=grid, global_step=step)

    def log_train_inverse_augmentations(
        self, step, x_u, pseudo_labels_inv, pred_s1_inv, pred_s2_inv
    ):
        if step % self.log_image_interval == 0:
            self._add_augmented_images(
                step,
                "training_augmentations",
                x_u,
                pseudo_labels_inv,
                pred_s1_inv,
                pred_s2_inv,
            )

    def log_validation_inverse_augmentations(
        self, step, x_u, pseudo_labels_inv, pred_s1_inv, pred_s2_inv
    ):
        if step % self.log_image_interval == 0:
            self._add_augmented_images(
                step,
                "validation_augmentations",
                x_u,
                pseudo_labels_inv,
                pred_s1_inv,
                pred_s2_inv,
            )
