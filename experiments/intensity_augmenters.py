import kornia.augmentation as K
import torch

from torch_em.transform.invertible_augmentations import (
    AugmentationSequential3D,
    FixMatchAugmenters,
    MeanTeacherAugmenters,
    UniMatchv2Augmenters,
)


WEAK_INTENSITY_AUGMENTATIONS = {
    "intensity": {
        "RandomGaussianBlur": {"kernel_size": (3, 3), "sigma": (0.1, 1.0)},
        "RandomGaussianNoise": {"mean": 0.0, "std": 0.05},
    },
    "geometrical": {}
}

STRONG_INTENSITY_AUGMENTATIONS = {
    "intensity": {
        "RandomGaussianBlur": {"kernel_size": (3, 3), "sigma": (0.5, 1.5)},
        "RandomGaussianNoise": {"mean": 0.0, "std": 0.1},
        "RandomGammaCorrection": {"gamma_range": (0.5, 1.0)},
        "RandomBrightnessShift": {"shift_range": (-0.1, 0.1)},
    },
    "geometrical": {}
}


class IntensityOnlyAugmenter(torch.nn.Module):
    """Augmenter with only intensity transforms; reverse_transform is identity.

    Affinity labels encode spatial offsets, so geometric augmentations would
    invalidate them. This wrapper skips geometry entirely.
    """

    def __init__(self, intensity_transforms):
        super().__init__()
        self.intensity_transforms = intensity_transforms

    def reset(self):
        pass

    def transform(self, x: torch.Tensor) -> torch.Tensor:
        return self.intensity_transforms(x)

    def reverse_transform(self, x: torch.Tensor) -> torch.Tensor:
        return x


def _build_intensity_augmentations(aug_dict: dict, ndim: int, p: float) -> K.AugmentationSequential:
    transforms_list = []
    for trafo, kwargs in aug_dict.items():
        assert trafo in dir(K), f"{trafo} not found in kornia.augmentation"
        transforms_list.append(getattr(K, trafo)(p=p, **kwargs))

    if ndim == 2:
        return K.AugmentationSequential(*transforms_list, data_keys=["input"], same_on_batch=False)
    elif ndim == 3:
        return AugmentationSequential3D(*transforms_list)
    else:
        raise ValueError(f"ndim must be 2 or 3, got {ndim}")


def _weak_augmenter(ndim: int, p: float) -> IntensityOnlyAugmenter:
    return IntensityOnlyAugmenter(
        _build_intensity_augmentations(WEAK_INTENSITY_AUGMENTATIONS["intensity"], ndim, p)
    )


def _strong_augmenter(ndim: int, p: float) -> IntensityOnlyAugmenter:
    return IntensityOnlyAugmenter(
        _build_intensity_augmentations(STRONG_INTENSITY_AUGMENTATIONS["intensity"], ndim, p)
    )


def get_unimatchv2_intensity_augmenters(ndim: int, p: float = 0.75) -> UniMatchv2Augmenters:
    """Intensity-only UniMatchV2 augmenters for CREMI affinity training."""
    return UniMatchv2Augmenters(
        ndim=ndim,
        weak=_weak_augmenter(ndim, p),
        strong1=_strong_augmenter(ndim, p),
        strong2=_strong_augmenter(ndim, p),
    )


def get_fixmatch_intensity_augmenters(ndim: int, p: float = 0.75) -> FixMatchAugmenters:
    """Intensity-only FixMatch augmenters for CREMI affinity training."""
    return FixMatchAugmenters(
        ndim=ndim,
        teacher=_weak_augmenter(ndim, p),
        student=_strong_augmenter(ndim, p),
    )


def get_mean_teacher_intensity_augmenters(ndim: int, p: float = 0.75) -> MeanTeacherAugmenters:
    """Intensity-only MeanTeacher augmenters for CREMI affinity training."""
    return MeanTeacherAugmenters(
        ndim=ndim,
        teacher=_weak_augmenter(ndim, p),
        student=_weak_augmenter(ndim, p),
    )
