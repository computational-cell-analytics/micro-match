import time
from copy import deepcopy
from typing import Callable, Optional

import torch
import torch_em
from torch_em.util import get_constructor_arguments
from torch_em.self_training.mean_teacher import MeanTeacherTrainer, Dummy

from torch_em.self_training.logger import SelfTrainingTensorboardLogger


class MicroMatchTrainer(MeanTeacherTrainer):
    """
    Trainer for semi-supervised learning and domain adaptation following the UniMatch v2 framework.
    """

    def __init__(
        self,
        **kwargs,
    ):
        super().__init__(**kwargs)

    def _apply_cutmix():  # implement so that augmentations are interchangeable
        ...
        return None

    def _train_epoch_unsupervised(): ...

    def _train_epoch_semisupervised(
        self, progress, backprop, forward_context
    ):  # TODO: adapt to UniMatch framework (2d, w/o cutmix)
        train_loader = zip(self.supervised_train_loader, self.unsupervised_train_loader)

        self.model.train()

        n_iter = 0
        t_per_iter = time.time()

        for i, ((x_s, y_s), (x_u_w, x_u_s1, x_u_s2)) in enumerate(train_loader):

            x_s, y_s = x_s.to(self.device), y_s.to(self.device)
            x_u_w, x_u_s1, x_u_s2 = (
                x_u_w.to(self.device),
                x_u_s1.to(self.device),
                x_u_s2.to(self.device),
            )

            # unsupervised teacher prediction
            with torch.no_grad():
                pred_u_w = self.teacher(x_u_w).detach()
                mask_u_w = pred_u_w.argmax(dim=1)

            # supervised student prediction
            pred_s = self.model(x_s)
            # supervised loss
            loss_s = self.supervised_loss(pred_s, y_s)

            # unsupervised student prediction
            pred_u_s1, pred_u_s2 = self.model(torch.cat((x_u_s1, x_u_s2)), comp_drop=True).chunk(2)  # TODO: comp_drop add to forward pass?
            # unsupervised loss
            loss_u_s1 = self.unsupervised_loss(pred_u_s1, mask_u_w)
            loss_u_s2 = self.unsupervised_loss(pred_u_s2, mask_u_w)

            loss_u = (loss_u_s1 + loss_u_s2) / 2.0

            # total loss
            loss = (loss_s + loss_u) / 2.0

            backprop(loss)

            if (
                self.logger is not None
            ):  # TODO whole logger part just copied, doesn't fit, update variables to save
                with torch.no_grad(), forward_context():
                    unsup_pred = (
                        self.model(torch.cat((x_u_s1, x_u_s2)))
                        if self._iteration % self.log_image_interval == 0
                        else None
                    )
                    supervised_pred = (
                        self.model(x_s)
                        if self._iteration % self.log_image_interval == 0
                        else None
                    )

                self.logger.log_train_supervised(
                    self._iteration, loss_s, x_s, y_s, supervised_pred
                )
                self.logger.log_train_unsupervised(
                    self._iteration,
                    loss_u,
                    x_u_w,
                    x_u_s1,
                    x_u_s2,
                    unsup_pred
                )

                self.logger.log_combined_loss(self._iteration, loss)
                lr = [pm["lr"] for pm in self.optimizer.param_groups][0]
                self.logger.log_lr(self._iteration, lr)

            with torch.no_grad():
                self._momentum_update()

            self._iteration += 1
            n_iter += 1
            if self._iteration >= self.max_iteration:
                break
            progress.update(1)

        t_per_iter = (time.time() - t_per_iter) / n_iter
        return t_per_iter

    def _validate_supervised(self, forward_context):
        metric_val = 0.0
        loss_val = 0.0

        for x, y in self.supervised_val_loader:
            x, y = x.to(self.device, non_blocking=True), y.to(
                self.device, non_blocking=True
            )
            with forward_context():
                loss, metric = self.supervised_loss_and_metric(self.model, x, y)
            loss_val += loss.item()
            metric_val += metric.item()

        metric_val /= len(self.supervised_val_loader)
        loss_val /= len(self.supervised_val_loader)

        if self.logger is not None:
            with forward_context():
                pred = self.model(x)
            self.logger.log_validation_supervised(
                self._iteration, metric_val, loss_val, x, y, pred
            )

        return metric_val

    def _validate_unsupervised(self, forward_context):
        metric_val = 0.0
        loss_val = 0.0

        for x1, x2 in self.unsupervised_val_loader:
            x1, x2 = x1.to(self.device, non_blocking=True), x2.to(
                self.device, non_blocking=True
            )
            teacher_input, model_input = x1, x2
            with forward_context():
                pseudo_labels, label_filter = self.pseudo_labeler(
                    self.teacher, teacher_input
                )
                loss, metric = self.unsupervised_loss_and_metric(
                    self.model, model_input, pseudo_labels, label_filter
                )
            loss_val += loss.item()
            metric_val += metric.item()

        metric_val /= len(self.unsupervised_val_loader)
        loss_val /= len(self.unsupervised_val_loader)

        if self.logger is not None:
            with forward_context():
                pred = self.model(model_input)
            self.logger.log_validation_unsupervised(
                self._iteration,
                metric_val,
                loss_val,
                x1,
                x2,
                pred,
                pseudo_labels,
                label_filter,
            )

        self.pseudo_labeler.step(
            metric_val, self._epoch
        )  # NOTE: scheduler added in validation step

        return metric_val

    def _validate_impl(self, forward_context):
        self.model.eval()

        with torch.no_grad():

            if self.supervised_val_loader is None:
                supervised_metric = None
            else:
                supervised_metric = self._validate_supervised(forward_context)

            if self.unsupervised_val_loader is None:
                unsupervised_metric = None
            else:
                unsupervised_metric = self._validate_unsupervised(forward_context)

        if unsupervised_metric is None:
            metric = supervised_metric
        elif supervised_metric is None:
            metric = unsupervised_metric
        else:
            metric = (supervised_metric + unsupervised_metric) / 2

        return metric
