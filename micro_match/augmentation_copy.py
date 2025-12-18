from typing import List, Tuple, Union
import numpy as np
import kornia
import torch
import torch_em
from torchvision import transforms
from torch_em.transforms.augmentation import KorniaAugmentationPipeline
from torch_em.util import ensure_tensor


class InvertibleAugmentationPipeline(KorniaAugmentationPipeline):
    """
    Kornia augmentation pipeline that:
      - applies all augmentations
      - records params ONLY for geometric augmentations
      - returns those params so they can be reused later
    """

    GEOMETRIC_AUGS = (
        kornia.augmentation.GeometricAugmentationBase2D,
        kornia.augmentation.GeometricAugmentationBase3D,
    )

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def __call__(self, *tensors: torch.Tensor):
        return self.forward(*tensors)

    def forward(self, *tensors: torch.Tensor) -> Tuple[List[torch.Tensor], List[Tuple[torch.nn.Module, dict]]]:

        interpolatable = [self.is_interpolatable(tensor) for tensor in tensors]
        tensors = [ensure_tensor(tensor, self.dtype) for tensor in tensors]

        params_inv: List[Tuple[torch.nn.Module, dict]] = []

        for aug in self.augmentations:
            is_geometric = isinstance(aug, self.GEOMETRIC_AUGS)

            # Apply to first tensor (sample randomness once)
            t0, params = self.transform_tensor(
                aug, tensors[0], interpolatable[0]
            )

            # Store params only for geometric augmentations
            if is_geometric:
                params_inv.append((aug, params))

            # Apply same params to remaining tensors
            transformed_tensors = [t0]
            for tensor, interpolate in zip(tensors[1:], interpolatable[1:]):
                tensor, _ = self.transform_tensor(
                    aug, tensor, interpolate, params=params
                )
                transformed_tensors.append(tensor)

            tensors = transformed_tensors

        return tensors, params_inv

    # @torch.no_grad()
    def inverse(
        self,
        tensors: List[torch.Tensor],
        params_inv: List[Tuple[torch.nn.Module, dict]],
    ) -> List[torch.Tensor]:
        """
        Invert previously applied geometric augmentations.

        Args:
            tensors: Augmented tensors to invert.
            invertible_params: Output of forward_with_params().

        Returns:
            List of tensors after inversion.
        """
        for aug, params in reversed(params_inv):
            tensors = [aug.inverse(t, params=params) for t in tensors]
        return tensors


AUGMENTATIONS = {
    "RandomAffine": {"degrees": 90, "scale": (0.9, 1.1)},
    "RandomAffine3D": {"degrees": (90, 90, 90), "scale": (0.0, 1.1)},
    "RandomDepthicalFlip3D": {},
    "RandomHorizontalFlip": {},
    "RandomHorizontalFlip3D": {},
    "RandomRotation": {"degrees": 90},
    "RandomRotation3D": {"degrees": (90, 90, 90)},
    "RandomVerticalFlip": {},
    "RandomVerticalFlip3D": {},
    "RandomElasticDeformation3D": {"alpha": [5, 5], "sigma": [30, 30]}
}
"""All available augmentations and their default parameters.
"""

DEFAULT_WEAK_AUGMENTATIONS = [
    kornia.augmentation.RandomHorizontalFlip(),
    kornia.augmentation.RandomRotation(90),
]


def create_augmentation(trafo):
    """@private
    """
    assert trafo in dir(kornia.augmentation) or trafo in globals().keys(), f"Transformation {trafo} not defined"
    if trafo in dir(kornia.augmentation):
        return getattr(kornia.augmentation, trafo)(**AUGMENTATIONS[trafo])
    return globals()[trafo](**AUGMENTATIONS[trafo])


def get_augmentations(ndim: Union[int, str] = 2, transforms=None, dtype: Union[str, torch.dtype] = torch.float32):
    """Get augmentation pipeline."""
    transforms = [create_augmentation(trafo) for trafo in transforms]
    assert all(isinstance(trafo, kornia.augmentation.base._AugmentationBase) for trafo in transforms)
    augmentations = InvertibleAugmentationPipeline(*transforms, dtype=dtype)
    return augmentations
