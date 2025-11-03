import time
from copy import deepcopy
from typing import Callable, Optional

import torch
import torch_em
from torch_em.util import get_constructor_arguments

from .logger import SelfTrainingTensorboardLogger


class Dummy(torch.nn.Module):
    init_kwargs = {}


class MicroMatchTrainer(torch_em.trainer.DefaultTrainer):
    """
    Trainer for semi-supervised learning and domain adaptation following the UniMatch v2 framework.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        unsupervised_train_loader: torch.utils.data.DataLoader,
        unsupervised_loss: torch.utils.data.DataLoader,  # nn.CrossEntropyLoss
        pseudo_labeler: Callable,
        supervised_train_loader: Optional[torch.utils.data.DataLoader] = None,
        unsupervised_val_loader: Optional[torch.utils.data.DataLoader] = None,
        supervised_val_loader: Optional[torch.utils.data.DataLoader] = None,
        supervised_loss: Optional[Callable] = None, # nn.CrossEntropyLoss
        unsupervised_loss_and_metric: Optional[Callable] = None,
        supervised_loss_and_metric: Optional[Callable] = None,
        logger=SelfTrainingTensorboardLogger,
        momentum: float = 0.999,
        sampler: Optional[Callable] = None,
        **kwargs,
    ):
        self.sampler = sampler
        # Do we have supervised data or not?
        if supervised_train_loader is None:
            # No. -> We use the unsupervised training logic.
            train_loader = unsupervised_train_loader
            self._train_epoch_impl = self._train_epoch_unsupervised
        else:
            # Yes. -> We use the semi-supervised training logic.
            assert supervised_loss is not None
            train_loader = supervised_train_loader if len(supervised_train_loader) < len(unsupervised_train_loader)\
                else unsupervised_train_loader
            self._train_epoch_impl = self._train_epoch_semisupervised

        self.unsupervised_train_loader = unsupervised_train_loader
        self.supervised_train_loader = supervised_train_loader

        # Check that we have at least one of supvervised / unsupervised val loader.
        assert sum((
            supervised_val_loader is not None,
            unsupervised_val_loader is not None,
        )) > 0
        self.supervised_val_loader = supervised_val_loader
        self.unsupervised_val_loader = unsupervised_val_loader

        if self.unsupervised_val_loader is None:
            val_loader = self.supervised_val_loader
        else:
            val_loader = self.unsupervised_train_loader

        # Check that we have at least one of supvervised / unsupervised loss and metric.
        assert sum((
            supervised_loss_and_metric is not None,
            unsupervised_loss_and_metric is not None,
        )) > 0
        self.supervised_loss_and_metric = supervised_loss_and_metric
        self.unsupervised_loss_and_metric = unsupervised_loss_and_metric

        # train_loader, val_loader, loss and metric may be unnecessarily deserialized
        kwargs.pop("train_loader", None)
        kwargs.pop("val_loader", None)
        kwargs.pop("metric", None)
        kwargs.pop("loss", None)
        super().__init__(
            model=model, train_loader=train_loader, val_loader=val_loader,
            loss=Dummy(), metric=Dummy(), logger=logger, **kwargs
        )

        self.unsupervised_loss = unsupervised_loss
        self.supervised_loss = supervised_loss

        self.pseudo_labeler = pseudo_labeler
        self.momentum = momentum

        with torch.no_grad():
            self.teacher = deepcopy(self.model)
            if self.reinit_teacher:
                for layer in self.teacher.children():
                    if hasattr(layer, "reset_parameters"):
                        layer.reset_parameters()
            for param in self.teacher.parameters():
                param.requires_grad = False

        self._kwargs = kwargs

    def save_checkpoint(self, name, current_metric, best_metric, **extra_save_dict):
        """@private
        """
        train_loader_kwargs = get_constructor_arguments(self.train_loader)
        val_loader_kwargs = get_constructor_arguments(self.val_loader)
        extra_state = {
            "teacher_state": self.teacher.state_dict(),
            "init": {
                "train_loader_kwargs": train_loader_kwargs,
                "train_dataset": self.train_loader.dataset,
                "val_loader_kwargs": val_loader_kwargs,
                "val_dataset": self.val_loader.dataset,
                "loss_class": "torch_em.self_training.mean_teacher.Dummy",
                "loss_kwargs": {},
                "metric_class": "torch_em.self_training.mean_teacher.Dummy",
                "metric_kwargs": {},
            },
        }
        extra_state.update(**extra_save_dict)
        super().save_checkpoint(name, current_metric, best_metric, **extra_state)

    def load_checkpoint(self, checkpoint="best"):
        """@private
        """
        save_dict = super().load_checkpoint(checkpoint)
        self.teacher.load_state_dict(save_dict["teacher_state"])
        self.teacher.to(self.device)
        return save_dict

    def _initialize(self, iterations, load_from_checkpoint, epochs=None):
        best_metric = super()._initialize(iterations, load_from_checkpoint, epochs)
        self.teacher.to(self.device)
        return best_metric
    
    def _apply_cutmix():  # implement so that augmentations are interchangeable
        ...
        return None
    
    def _train_epoch_unsupervised():
        ...

    def _train_epoch_semisupervised(self, progress, backprop, forward_context):
        train_loader = zip(self.supervised_train_loader, self.unsupervised_train_loader)

        self.model.train()

        n_iter = 0
        t_per_iter = time.time()

        for i, ((x_s, y_s),
                (x_u_w, x_u_s1, x_u_s2, ignore_mask, cutmix_box1, cutmix_box2)) in enumerate(train_loader):

            x_s, y_s = x_s.to(self.device), y_s.to(self.device)
            x_u_w, x_u_s1, x_u_s2 = x_u_w.to(self.device), x_u_s1.to(self.device), x_u_s2.to(self.device)
            ignore_mask, cutmix_box1, cutmix_box2 = ignore_mask.to(self.device), cutmix_box1.to(self.device), cutmix_box2.to(self.device)

            # unsupervised teacher prediction
            with torch.no_grad():
                pred_u_w = self.teacher(x_u_w).detach()
                conf_u_w = pred_u_w.softmax(dim=1).max(dim=1)[0]
                mask_u_w = pred_u_w.argmax(dim=1)

            # add cut mix augmentations
            x_u_s1[cutmix_box1.unsqueeze(1).expand(x_u_s1.shape) == 1] = x_u_s1.flip(0)[cutmix_box1.unsqueeze(1).expand(x_u_s1.shape) == 1]
            x_u_s2[cutmix_box2.unsqueeze(1).expand(x_u_s2.shape) == 1] = x_u_s2.flip(0)[cutmix_box2.unsqueeze(1).expand(x_u_s2.shape) == 1]
            
            # supervised student prediction
            pred_s = self.model(x_s)
            # unsupervised student prediction
            pred_u_s1, pred_u_s2 = self.model(torch.cat((x_u_s1, x_u_s2)), comp_drop=True).chunk(2)
            
            mask_u_w_cutmixed1, conf_u_w_cutmixed1, ignore_mask_cutmixed1 = mask_u_w.clone(), conf_u_w.clone(), ignore_mask.clone()
            mask_u_w_cutmixed2, conf_u_w_cutmixed2, ignore_mask_cutmixed2 = mask_u_w.clone(), conf_u_w.clone(), ignore_mask.clone()

            mask_u_w_cutmixed1[cutmix_box1 == 1] = mask_u_w.flip(0)[cutmix_box1 == 1]
            conf_u_w_cutmixed1[cutmix_box1 == 1] = conf_u_w.flip(0)[cutmix_box1 == 1]
            ignore_mask_cutmixed1[cutmix_box1 == 1] = ignore_mask.flip(0)[cutmix_box1 == 1]
            
            mask_u_w_cutmixed2[cutmix_box2 == 1] = mask_u_w.flip(0)[cutmix_box2 == 1]
            conf_u_w_cutmixed2[cutmix_box2 == 1] = conf_u_w.flip(0)[cutmix_box2 == 1]
            ignore_mask_cutmixed2[cutmix_box2 == 1] = ignore_mask.flip(0)[cutmix_box2 == 1]
            
            # supervised loss
            loss_s = self.supervised_loss(pred_s, y_s)

            # unsupervised loss
            conf_thresh = 0.95  # NOTE: what works?
            loss_u_s1 = self.unsupervised_loss(pred_u_s1, mask_u_w_cutmixed1)
            loss_u_s1 = loss_u_s1 * ((conf_u_w_cutmixed1 >= conf_thresh) & (ignore_mask_cutmixed1 != 255))
            loss_u_s1 = loss_u_s1.sum() / (ignore_mask_cutmixed1 != 255).sum().item()
            
            loss_u_s2 = self.unsupervised_loss(pred_u_s2, mask_u_w_cutmixed2)
            loss_u_s2 = loss_u_s2 * ((conf_u_w_cutmixed2 >= conf_thresh) & (ignore_mask_cutmixed2 != 255))
            loss_u_s2 = loss_u_s2.sum() / (ignore_mask_cutmixed2 != 255).sum().item()
            
            loss_u = (loss_u_s1 + loss_u_s2) / 2.0
            
            # total loss
            loss = (loss_s + loss_u) / 2.0

            backprop(loss)

            if self.logger is not None: # FIXME whole logger part just copied, doesn't fit, update variables to save
                with torch.no_grad(), forward_context():
                    unsup_pred = self.model(torch.cat((x_u_s1, x_u_s2))) if self._iteration % self.log_image_interval == 0 else None
                    supervised_pred = self.model(x_s) if self._iteration % self.log_image_interval == 0 else None

                self.logger.log_train_supervised(self._iteration, loss_s, x_s, y_s, supervised_pred)
                self.logger.log_train_unsupervised(
                    self._iteration, loss_u, x_u_w, x_u_s1, x_u_s2, unsup_pred, pseudo_labels, label_filter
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
            x, y = x.to(self.device, non_blocking=True), y.to(self.device, non_blocking=True)
            with forward_context():
                loss, metric = self.supervised_loss_and_metric(self.model, x, y)
            loss_val += loss.item()
            metric_val += metric.item()

        metric_val /= len(self.supervised_val_loader)
        loss_val /= len(self.supervised_val_loader)

        if self.logger is not None:
            with forward_context():
                pred = self.model(x)
            self.logger.log_validation_supervised(self._iteration, metric_val, loss_val, x, y, pred)

        return metric_val

    def _validate_unsupervised(self, forward_context):
        metric_val = 0.0
        loss_val = 0.0

        for x1, x2 in self.unsupervised_val_loader:
            x1, x2 = x1.to(self.device, non_blocking=True), x2.to(self.device, non_blocking=True)
            teacher_input, model_input = x1, x2
            with forward_context():
                pseudo_labels, label_filter = self.pseudo_labeler(self.teacher, teacher_input)
                loss, metric = self.unsupervised_loss_and_metric(self.model, model_input, pseudo_labels, label_filter)
            loss_val += loss.item()
            metric_val += metric.item()

        metric_val /= len(self.unsupervised_val_loader)
        loss_val /= len(self.unsupervised_val_loader)

        if self.logger is not None:
            with forward_context():
                pred = self.model(model_input)
            self.logger.log_validation_unsupervised(
                self._iteration, metric_val, loss_val, x1, x2, pred, pseudo_labels, label_filter
            )

        self.pseudo_labeler.step(metric_val, self._epoch) # NOTE: scheduler added in validation step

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