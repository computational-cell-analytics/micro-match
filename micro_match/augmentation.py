from typing import Callable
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

DEFAULT_STRONG_2D_AUGMENTATIONS = {
    "intensity": {
        "GaussianBlur": {},
        "AdditiveGaussianNoise": {"scale": (0, 0.5), "clip_kwargs": False},
    },
    "geometrical": {
        "RandomHorizontalFlip": {},
        "RandomVerticalFlip": {},
        "RandomRotation90": {"times": 1},
    }
}


TORCH_EM_INTENSITY_MAP = {
    "GaussianBlur": torch_em.transform.raw.GaussianBlur,
    "AdditiveGaussianNoise": torch_em.transform.raw.AdditiveGaussianNoise,
    "PoissonNoise": torch_em.transform.raw.PoissonNoise,
    "AdditivePoissonNoise": torch_em.transform.raw.AdditivePoissonNoise,
    "RandomContrast": torch_em.transform.raw.RandomContrast,
}


def get_intensity_augmentations(aug_name: str, p: float = 0.75) -> callable:
    if aug_name == "weak":
        aug_dict = DEFAULT_WEAK_2D_AUGMENTATIONS["intensity"]
    elif aug_name == "strong":
        aug_dict = DEFAULT_STRONG_2D_AUGMENTATIONS["intensity"]

    transforms_list = []
    for trafo, kwargs in aug_dict.items():
        assert trafo in TORCH_EM_INTENSITY_MAP, f"{trafo} not found in torch_em.transform.raw"
        transforms_list.append(transforms.RandomApply(
            [TORCH_EM_INTENSITY_MAP[trafo](**kwargs)], p=p
        ))
    aug = transforms.Compose(transforms_list)
    norm = torch_em.transform.raw.normalize  # normalize again after aug

    return torch_em.transform.raw.get_raw_transform(normalizer=norm, augmentation1=aug)


def get_geometrical_augmentations(aug_name, p: float = 0.75) -> callable:
    if aug_name == "weak":
        aug_dict = DEFAULT_WEAK_2D_AUGMENTATIONS["geometrical"]
    elif aug_name == "strong":
        aug_dict = DEFAULT_STRONG_2D_AUGMENTATIONS["geometrical"]

    transforms_list = []
    for trafo, kwargs in aug_dict.items():
        assert trafo in dir(K), f"{trafo} not found in kornia.augmentation"
        transforms_list.append(getattr(K, trafo)(p=p, **kwargs))
    return K.AugmentationSequential(*transforms_list, data_keys=["input"])


def get_augmentations(aug_name: str, p: float = 0.75):
    if aug_name == "weak":
        print(aug_name)
        intensity_transforms = get_intensity_augmentations(aug_name, p=p)
        geometrical_transforms = get_geometrical_augmentations(aug_name, p=p)
    elif aug_name == "strong":
        intensity_transforms = get_intensity_augmentations(aug_name, p=p)
        geometrical_transforms = get_geometrical_augmentations(aug_name, p=p)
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
        self.weak = weak or InvertibleAugmenter(*get_augmentations("weak"))
        self.strong1 = strong1 or InvertibleAugmenter(*get_augmentations("strong"))
        self.strong2 = strong2 or InvertibleAugmenter(*get_augmentations("strong"))

    def reset_all(self):
        self.weak.reset()
        self.strong1.reset()
        self.strong2.reset()



def main():
    augmenter = MicroMatchAugmenters()
    x = torch.randn(1, 1, 128, 128)
    x_aug = augmenter.weak.transform(x)
    x_inv = augmenter.weak.reverse_transform(x_aug)

    import napari
    v = napari.Viewer()
    v.add_image(x[0, 0].numpy(), name="original")
    v.add_image(x_aug[0, 0].numpy(), name="augmented")
    v.add_image(x_inv[0, 0].numpy(), name="inverted")
    napari.run()

if __name__ == "__main__":
    main()
