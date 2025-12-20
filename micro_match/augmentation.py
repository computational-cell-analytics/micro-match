from typing import Callable
import kornia
import torch
import torch_em
from torchvision import transforms
import kornia.augmentation as K


DEFAULT_WEAK_2D_AUGMENTATIONS = {
    "intensity": {
        "GaussianBlur": {},
        "AdditiveGaussianNoise": {"scale": (0, 0.15), "clip_kwargs": False},
    },
    "geometrical": {
        "RandomHorizontalFlip": {},
        "RandomVerticalFlip": {},
        "RandomRotation90": {"times": 1},
    }
}

DEFAULT_STRONG_AUGMENTATIONS = {
    "intensity": {
        "GaussianBlur": {},
        "AdditiveGaussianNoise": {"scale": (0, 0.15), "clip_kwargs": False},
    },
    "geometrical": {
        "RandomHorizontalFlip": {},
        "RandomVerticalFlip": {},
        "RandomRotation90": {"times": 1},
    }
}


def get_intensity_augmentations(aug_name, p: float = 0.75) -> callable:
    aug = transforms.Compose([
        transforms.RandomApply([torch_em.transform.raw.GaussianBlur()], p=p),
        transforms.RandomApply([torch_em.transform.raw.AdditiveGaussianNoise(
            scale=(0, 0.15), clip_kwargs=False)], p=p
        ),
    ])
    return torch_em.transform.raw.get_raw_transform(augmentation1=aug)  # wrapper needed?


def get_geometrical_augmentations(aug_name, p: float = 0.75) -> callable:
    if aug_name == "weak":
        aug_dict = DEFAULT_WEAK_2D_AUGMENTATIONS["geometrical"]
    elif aug_name == "strong":
        aug_dict = DEFAULT_STRONG_AUGMENTATIONS["geometrical"]

    transforms = []
    for trafo in aug_dict.keys():
        assert trafo in dir(kornia.augmentation)
        transforms.append(getattr(kornia.augmentation, trafo)(**aug_dict[trafo]))
    return K.AugmentationSequential(*transforms, data_keys=["input"])
# und wie gibt man dann das p ein?


def get_augmentations(aug_name: str):
    if aug_name == "weak":
        intensity_transforms = get_intensity_augmentations(aug_name)
        geometrical_transforms = get_geometrical_augmentations(aug_name)
    if aug_name == "strong":
        intensity_transforms = get_intensity_augmentations(aug_name)
        geometrical_transforms = get_geometrical_augmentations(aug_name)
    else:
        raise ValueError(f"aug_name must be 'weak' or 'strong', got {aug_name}")

    return intensity_transforms, geometrical_transforms


class InvertibleAugmenter(torch.nn.Module):

    def __init__(
        self,
        intensity_transforms: Callable[[torch.Tensor], torch.Tensor],
        geometrical_transforms: K.AugmentationSequential,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.intensity_transforms = intensity_transforms
        self.geometrical_transforms = geometrical_transforms

    def reset(self):
        self.params = None

    def transform(self, x: torch.Tensor) -> torch.Tensor:
        x = self.intensity_transforms(x)
        x = self.geometrical_transforms(x)

        self.params = self.geometrical_transforms._params

        return x

    def reverse_transform(self, x: torch.Tensor) -> torch.Tensor:
        x_inv = self.geometrical_transforms.inverse(x, params=self.params)
        return x_inv


class MicroMatchAugmenters:
    def __init__(
        self,
        weak=None,
        strong1=None,
        strong2=None,
    ):
        self.weak = weak or InvertibleAugmenter(get_augmentations("weak"))
        self.strong1 = strong1 or InvertibleAugmenter(get_augmentations("strong"))
        self.strong2 = strong2 or InvertibleAugmenter(get_augmentations("strong"))

    def reset_all(self):
        self.weak.reset()
        self.strong1.reset()
        self.strong2.reset()
