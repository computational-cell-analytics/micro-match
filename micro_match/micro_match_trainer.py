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

    def unetr_decoder_prediction(self, model, features, input_shape, original_shape):

        z9 = model.deconv1(features)  # w/o skipped_connections!
        z6 = model.deconv2(z9)
        z3 = model.deconv3(z6)
        z0 = model.deconv4(z3)

        updated_from_encoder = [z9, z6, z3]

        x = model.base(features)
        x = model.decoder(x, encoder_inputs=updated_from_encoder)
        x = model.deconv_out(x)

        x = torch.cat([x, z0], dim=1)
        x = model.decoder_head(x)

        x = model.out_conv(x)
        if model.final_activation is not None:
            x = model.final_activation(x)

        x = model.postprocess_masks(x, input_shape, original_shape)
        return x

    def predict_with_comp_drop(self, model, input_):

        original_shape = input_[0].shape[2:]  # assuming input_ is a tensor of shape [2, B, C, H, W]

        x_s1, input_shape_s1 = model.preprocess(input_[0])
        x_s2, input_shape_s2 = model.preprocess(input_[1])

        features_s1 = model.encoder(x_s1)  # output dimensions: [B, 256, H/16, W/16]
        features_s2 = model.encoder(x_s2)  # output dimensions: [B, 256, H/16, W/16]

        batch_size = features_s1.shape[0]
        dim = features_s1.shape[1]

        binom = torch.distributions.binomial.Binomial(probs=0.5)

        dropout_mask1 = binom.sample((batch_size, dim)).to(input_.device) * 2.0
        dropout_mask1 = dropout_mask1.unsqueeze(-1).unsqueeze(-1)

        dropout_mask2 = 2.0 - dropout_mask1

        # NOTE: in the UniMatch v2 code some samples of the batch stay unchanged!
        # Keep some samples unchanged (code block not tested)
        # dropout_prob = 0.5
        # num_kept = int(batch_size * (1 - dropout_prob))
        # kept_indexes = torch.randperm(batch_size, device=input_.device)[:num_kept]

        # dropout_mask1[kept_indexes, :] = 1.0
        # dropout_mask2[kept_indexes, :] = 1.0

        dropped_features_s1 = features_s1 * dropout_mask1
        dropped_features_s2 = features_s2 * dropout_mask2

        pred_s1 = self.unetr_decoder_prediction(model, dropped_features_s1, input_shape_s1, original_shape)
        pred_s2 = self.unetr_decoder_prediction(model, dropped_features_s2, input_shape_s2, original_shape)

        return [pred_s1, pred_s2]

    def _train_epoch_unsupervised(): ...

    def _train_epoch_semisupervised(
        self, progress, forward_context, backprop
    ):
        train_loader = zip(self.supervised_train_loader, self.unsupervised_train_loader)
        print(self.device)
        self.model.train()

        n_iter = 0
        t_per_iter = time.time()

        for i, ((x_s, y_s), (x_u_w, x_u_s1, x_u_s2)) in enumerate(train_loader):

            x_s, y_s = x_s.to(self.device, non_blocking=True), y_s.to(self.device, non_blocking=True)
            x_u_w, x_u_s1, x_u_s2 = (
                x_u_w.to(self.device, non_blocking=True),
                x_u_s1.to(self.device, non_blocking=True),
                x_u_s2.to(self.device, non_blocking=True),
            )
            print(x_s.shape, y_s.shape)
            # supervised loss (supervised student prediction)
            supervised_loss = self.supervised_loss(self.model, x_s, y_s)

            # # Compute the pseudo labels (unsupervised teacher prediction)
            with forward_context(), torch.no_grad():
                pseudo_labels, label_filter = self.pseudo_labeler(self.teacher, x_u_w)  # mask_u_w is analogous to pseudo_labels

            # Perform unsupervised training
            with forward_context():
                unsupervised_loss = self.unsupervised_loss(
                    self.model,
                    torch.stack((x_u_s1, x_u_s2)),
                    pseudo_labels,
                    label_filter,
                    predict_fn=self.predict_with_comp_drop,
                )

            loss = (supervised_loss + unsupervised_loss) / 2
            backprop(loss)
            
            # TODO update logger
            if (
                self.logger is not None
            ):
                with torch.no_grad(), forward_context():
                    unsup_pred_s1 = (
                        self.model(x_u_s1)
                        if self._iteration % self.log_image_interval == 0
                        else None
                    )
                    unsup_pred_s2 = (
                        self.model(x_u_s2)
                        if self._iteration % self.log_image_interval == 0
                        else None
                    )
                    supervised_pred = (
                        self.model(x_s)
                        if self._iteration % self.log_image_interval == 0
                        else None
                    )

                self.logger.log_train_supervised(
                    self._iteration, supervised_loss, x_s, y_s, supervised_pred
                )
                self.logger.log_train_unsupervised(
                    self._iteration,
                    unsupervised_loss,
                    x_u_w,
                    x_u_s1,
                    x_u_s2,
                    unsup_pred_s1,
                    unsup_pred_s2,
                    pseudo_labels,
                    label_filter,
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
            x, y = (
                x.to(self.device, non_blocking=True),
                y.to(self.device, non_blocking=True)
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

        for x_w, x_s1, x_s2 in self.unsupervised_val_loader:
            x_w, x_s1, x_s2 = (
                x_w.to(self.device, non_blocking=True),
                x_s1.to(self.device, non_blocking=True),
                x_s2.to(self.device, non_blocking=True)
            )

            with forward_context():
                pseudo_labels, label_filter = self.pseudo_labeler(
                    self.teacher, x_w
                )
                loss, metric = self.unsupervised_loss_and_metric(
                    self.model, torch.stack((x_s1, x_s2)), pseudo_labels, label_filter
                )
            loss_val += loss.item()
            metric_val += metric.item()

        metric_val /= len(self.unsupervised_val_loader)
        loss_val /= len(self.unsupervised_val_loader)

        if self.logger is not None:
            with forward_context():
                pred_s1 = self.model(x_s1)
                pred_s2 = self.model(x_s2)
            self.logger.log_validation_unsupervised(
                self._iteration,
                metric_val,
                loss_val,
                x_w,
                x_s1,
                x_s2,
                pred_s1,
                pred_s2,
                pseudo_labels,
                label_filter,
            )

        self.pseudo_labeler.step(
            metric_val, self._epoch
        )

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
