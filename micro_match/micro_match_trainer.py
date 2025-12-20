import time

import torch
from torch_em.self_training.mean_teacher import MeanTeacherTrainer


class MicroMatchTrainer(MeanTeacherTrainer):
    """
    Trainer for semi-supervised learning and domain adaptation following the UniMatch v2 framework.
    """

    def __init__(
        self, augmenter, **kwargs
    ):
        super().__init__(**kwargs)
        self.augmenter = augmenter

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
        self.model.train()

        n_iter = 0
        t_per_iter = time.time()

        for i, ((x_s, y_s), x_u) in enumerate(train_loader):

            # apply augmentations
            # x_u_w = self.augmenter.weak.transform(x_u)
            # x_u_s1, x_u_s2 = self.augmenter.strong1.transform(x_u), self.augmenter.strong2.transform(x_u)

            # import napari
            # v = napari.Viewer()
            # v.add_image(x_u, name="original")
            # v.add_image(x_u_w, name="weakly_augmented")
            # v.add_image(x_u_s1, name="strongly_augmented_1")
            # v.add_image(x_u_s2, name="strongly_augmented_2")
            # napari.run()
            # breakpoint()

            x_s, y_s = x_s.to(self.device, non_blocking=True), y_s.to(self.device, non_blocking=True)
            x_u = x_u.to(self.device, non_blocking=True)

            x_u_w = self.augmenter.weak.transform(x_u)
            x_u_s1, x_u_s2 = self.augmenter.strong1.transform(x_u), self.augmenter.strong2.transform(x_u)

            # supervised loss (supervised student prediction)
            pred_s = self.model(x_s)
            supervised_loss = self.supervised_loss(pred_s, y_s)

            # x_u_inv = self.augmenter.weak_reverse_transform(x_u_w)
            # x_u_s1_inv, x_u_s2_inv = self.augmenter.strong_reverse_transform(x_u_s1, x_u_s2)

            # Compute the pseudo labels (unsupervised teacher prediction)
            with forward_context(), torch.no_grad():
                pseudo_labels, label_filter = self.pseudo_labeler(self.teacher, x_u_w)
                pseudo_labels_inv = self.augmenter.weak.reverse_transform(pseudo_labels)
                label_filter_inv = self.augmenter.weak.reverse_transform(label_filter)

            # Perform unsupervised training
            with forward_context():
                predictions_u = self.predict_with_comp_drop(self.model, torch.stack((x_u_s1, x_u_s2)))
                pred_s1_inv = self.augmenter.strong1.reverse_transform(predictions_u[0])
                pred_s2_inv = self.augmenter.strong2.reverse_transform(predictions_u[1])
                unsupervised_loss = self.unsupervised_loss(
                    torch.stack((pred_s1_inv, pred_s2_inv)),
                    pseudo_labels_inv,
                    label_filter_inv,
                    pred_dim=2,
                )

            import napari
            v = napari.Viewer()
            v.add_image(x_u.cpu().numpy(), name="original")
            v.add_image(x_u_w.cpu().numpy(), name="weakly_augmented")
            v.add_image(x_u_s1.cpu().numpy(), name="strongly_augmented_1")
            v.add_image(x_u_s2.cpu().numpy(), name="strongly_augmented_2")
            v.add_image(pseudo_labels.cpu().numpy(), name="pseudo_labels")
            v.add_image(pseudo_labels_inv.cpu().numpy(), name="pseudo_labels_inverted")
            v.add_image(pred_s1_inv.detach().cpu().numpy(), name="pred_strong1_inverted")
            v.add_image(pred_s2_inv.detach().cpu().numpy(), name="pred_strong2_inverted")
            napari.run()
            breakpoint()

            loss = (supervised_loss + unsupervised_loss) / 2
            backprop(loss)

            if (
                self.logger is not None
            ):
                with torch.no_grad(), forward_context():
                    if self._iteration % self.log_image_interval == 0:
                        unsup_pred_s1 = predictions_u[0]
                        unsup_pred_s2 = predictions_u[1]
                        supervised_pred = pred_s
                    else:
                        unsup_pred_s1 = None
                        unsup_pred_s2 = None
                        supervised_pred = None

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

            self.augmenter.reset_all()
            print("Parameter resetted?", self.augmenter.weak.params)
            breakpoint()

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
                pred = self.model(x)
                loss, metric = self.supervised_loss_and_metric(pred, y)
                loss_val += loss.item()
            metric_val += metric.item()

        metric_val /= len(self.supervised_val_loader)
        loss_val /= len(self.supervised_val_loader)

        if self.logger is not None:
            self.logger.log_validation_supervised(
                self._iteration, metric_val, loss_val, x, y, pred
            )

        return metric_val

    def _validate_unsupervised(self, forward_context):
        metric_val = 0.0
        loss_val = 0.0

        for x in self.unsupervised_val_loader:
            x = x.to(self.device, non_blocking=True)

            # apply augmentations
            x_w = self.augmenter.weak.transform(x)
            x_s1, x_s2 = self.augmenter.strong1.transform(x), self.augmenter.strong2.transform(x)

            # Compute the pseudo labels (unsupervised teacher prediction)
            with forward_context():
                pseudo_labels, label_filter = self.pseudo_labeler(self.teacher, x_w)
                pseudo_labels_inv = self.augmenter.weak.reverse_transform(pseudo_labels)
                label_filter_inv = self.augmenter.weak.reverse_transform(label_filter)

                predictions = self.predict_with_comp_drop(self.model, torch.stack((x_s1, x_s2)))
                pred_s1_inv = self.augmenter.strong1.reverse_transform(predictions[0])
                pred_s2_inv = self.augmenter.strong2.reverse_transform(predictions[1])

                loss, metric = self.unsupervised_loss_and_metric(
                    torch.stack((pred_s1_inv, pred_s2_inv)),
                    pseudo_labels_inv,
                    label_filter_inv,
                    pred_dim=2,
                )
            loss_val += loss.item()
            metric_val += metric.item()

        metric_val /= len(self.unsupervised_val_loader)
        loss_val /= len(self.unsupervised_val_loader)

        if self.logger is not None:
            self.logger.log_validation_unsupervised(
                self._iteration,
                metric_val,
                loss_val,
                x_w,
                x_s1,
                x_s2,
                predictions[0],
                predictions[1],
                pseudo_labels,
                label_filter,
            )

        self.pseudo_labeler.step(
            metric_val, self._epoch
        )

        self.augmenter.reset_all()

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
