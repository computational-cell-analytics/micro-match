import kornia.augmentation as K
import torch

from torch_em.transform.invertible_augmentations import (
    get_intensity_augmentations,
    AugmentationSequential3D,
    FixMatchAugmenters,
    MeanTeacherAugmenters,
    UniMatchv2Augmenters,
)


# WEAK_INTENSITY_AUGMENTATIONS = {
#     "intensity": {
#         "RandomGaussianBlur": {"kernel_size": (3, 3), "sigma": (0.1, 1.0)},
#         "RandomGaussianNoise": {"mean": 0.0, "std": 0.05},
#     },
#     "geometrical": {}
# }

# STRONG_INTENSITY_AUGMENTATIONS = {
WEAK_INTENSITY_AUGMENTATIONS = {
    "intensity": {
        "RandomGaussianBlur": {"kernel_size": (3, 3), "sigma": (0.5, 1.5)},
        # "RandomGamma": {"gamma": (0.9, 1.0)},
        "RandomBrightness": {"brightness": (0.9, 1.1)},
        "RandomGaussianNoise": {"mean": 0.0, "std": 0.2},
    },
    "geometrical": {}
}

STRONG_INTENSITY_AUGMENTATIONS = {  # stronger!
    "intensity": {
        "RandomGaussianBlur": {"kernel_size": (5, 5), "sigma": (1.0, 3)},
        # "RandomGamma": {"gamma": (0.8, 1.0)},
        "RandomBrightness": {"brightness": (0.6, 1.4)},
        "RandomGaussianNoise": {"mean": 0.0, "std": 0.5},
    },
    "geometrical": {}
}


class IntensityOnlyAugmenter(torch.nn.Module):
    """Augmenter with only intensity transforms; reverse_transform is identity.

    Affinity labels encode spatial offsets, so geometric augmentations would
    invalidate them. This wrapper skips geometry entirely.
    """

    def __init__(self, intensity_transforms, clip_max=None):
        super().__init__()
        self.intensity_transforms = intensity_transforms
        self.clip_max = clip_max

    def reset(self):
        pass

    def transform(self, x: torch.Tensor) -> torch.Tensor:
        if self.clip_max is not None and self.clip_max > 1.0:
            x = self.intensity_transforms(x / self.clip_max) * self.clip_max
        else:
            x = self.intensity_transforms(x)
        if self.clip_max is not None:
            x = torch.clamp(x, 0.0, self.clip_max)
        return x

    def reverse_transform(self, x: torch.Tensor) -> torch.Tensor:
        return x


def _weak_augmenter(ndim: int, clip_max: float, p: float) -> IntensityOnlyAugmenter:
    return IntensityOnlyAugmenter(
        get_intensity_augmentations(ndim, aug_dict=WEAK_INTENSITY_AUGMENTATIONS["intensity"], p=p),
        clip_max=clip_max
    )


def _strong_augmenter(ndim: int, clip_max: float, p: float) -> IntensityOnlyAugmenter:
    return IntensityOnlyAugmenter(
        get_intensity_augmentations(ndim, aug_dict=STRONG_INTENSITY_AUGMENTATIONS["intensity"], p=p),
        clip_max=clip_max
    )


def get_unimatchv2_intensity_augmenters(ndim: int, clip_max: float = None, p: float = 0.75) -> UniMatchv2Augmenters:
    """Intensity-only UniMatchV2 augmenters for CREMI affinity training."""
    return UniMatchv2Augmenters(
        ndim=ndim,
        weak=_weak_augmenter(ndim, clip_max, p),
        strong1=_strong_augmenter(ndim, clip_max, p),
        strong2=_strong_augmenter(ndim, clip_max, p),
    )


def get_fixmatch_intensity_augmenters(ndim: int, clip_max: float = None, p: float = 0.75) -> FixMatchAugmenters:
    """Intensity-only FixMatch augmenters for CREMI affinity training."""
    return FixMatchAugmenters(
        ndim=ndim,
        teacher=_weak_augmenter(ndim, clip_max, p),
        student=_strong_augmenter(ndim, clip_max, p),
    )


def get_mean_teacher_intensity_augmenters(ndim: int, clip_max: float = None, p: float = 0.75) -> MeanTeacherAugmenters:
    """Intensity-only MeanTeacher augmenters for CREMI affinity training."""
    return MeanTeacherAugmenters(
        ndim=ndim,
        teacher=_weak_augmenter(ndim, clip_max, p),
        student=_weak_augmenter(ndim, clip_max, p),
    )
