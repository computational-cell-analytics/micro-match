from typing import Optional, Callable

import torch
import torch_em
import torch.nn as nn
from torch_em.loss import DiceLoss


class MicroMatchTrainingLoss(nn.Module):

    def __init__(self, loss: nn.Module = torch_em.loss.DiceLoss(), activation: Optional[nn.Module] = None):
        super().__init__()
        self.activation = activation
        self.loss = loss
        self.init_kwargs = {}

    def __call__(
        self, model: nn.Module, input_: torch.Tensor, labels: torch.Tensor, label_filter: Optional[torch.Tensor] = None, predict_fn: Optional[Callable] = None
    ) -> torch.Tensor:
        """Compute the loss for self-training.

        Args:
            model: The model.
            input_: The model inputs for this batch.
            labels: The (pseudo) labels for this batch.
            label_filter: A mask to exclude from the loss computation.

        Returns:
            The loss value.
        """
        if predict_fn is not None:
            print("predict with complementary dropout")
            predictions = predict_fn(model, input_)
            if self.activation is not None:
                predictions = self.activation(predictions)
            if label_filter is None:
                loss = (self.loss(predictions[0], labels) + self.loss(predictions[1], labels)) / 2
            else:
                loss = (self.loss(
                    predictions[0] * label_filter, labels * label_filter
                ) + self.loss(predictions[1] * label_filter, labels * label_filter)) / 2

        else:
            print("supervised with 1 input")
            prediction = model(input_)
            if self.activation is not None:
                prediction = self.activation(prediction)
            if label_filter is None:
                loss = self.loss(prediction, labels)
            else:
                loss = self.loss(prediction * label_filter, labels * label_filter)
        return loss


class MicroMatchTrainingLossAndMetric(nn.Module):
    """Loss and metric function for self training.

    Similar to `DefaultSelfTrainingLoss`, but computes loss and metric value in one call
    to avoid running prediction with the model twice.

    Args:
        loss: The internal loss function to use for comparing predictions of the teacher and student model.
        metric: The internal metric function to use for comparing predictions of the teacher and student model.
        activation: The activation function to be applied to the prediction before passing it to the loss.
    """
    def __init__(
        self,
        loss: nn.Module = torch_em.loss.DiceLoss(),
        metric: nn.Module = torch_em.loss.DiceLoss(),
        activation: Optional[nn.Module] = None
    ):
        super().__init__()
        self.activation = activation
        self.loss = loss
        self.metric = metric
        self.init_kwargs = {}

    def __call__(self, model, input_, labels, label_filter=None):

        if input_.dim() == 5:  # TODO: only works for 2d input
            input_s1 = input_[0]
            input_s2 = input_[1]
            prediction_s1 = model(input_s1)
            prediction_s2 = model(input_s2)
            if self.activation is not None:
                prediction_s1 = self.activation(prediction_s1)
                prediction_s2 = self.activation(prediction_s2)
            if label_filter is None:
                loss = (self.loss(prediction_s1, labels) + self.loss(prediction_s2, labels)) / 2
            else:
                loss = (self.loss(
                    prediction_s1 * label_filter, labels * label_filter
                ) + self.loss(prediction_s2 * label_filter, labels * label_filter)) / 2
            metric = (self.metric(prediction_s1, labels) + self.metric(prediction_s2, labels)) / 2

        else:
            prediction = model(input_)
            if self.activation is not None:
                prediction = self.activation(prediction)
            if label_filter is None:
                loss = self.loss(prediction, labels)
            else:
                loss = self.loss(prediction * label_filter, labels * label_filter)
            metric = self.metric(prediction, labels)

        return loss, metric
