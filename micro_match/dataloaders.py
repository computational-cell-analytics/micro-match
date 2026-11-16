from typing import Callable, Dict, Optional
import numpy as np
import torch
import torch_em
import kornia.augmentation as K
from torch_em.transform.augmentation import KorniaAugmentationPipeline
from torch_em.transform.raw import get_raw_transform, normalize, GaussianBlur, AdditiveGaussianNoise
from torch_em.transform.label import PerObjectDistanceTransform
from micro_sam.v1.training.util import identity
from torchvision import transforms
from micro_match.util import normalize_percentile_to_0_1, normalize_percentile_to_0_255, normalize_to_0_255

def identity_transform(raw, labels):
    return raw, labels


class ArtifactSliceSampler:
    """Reject patches containing (partly) missing slices, i.e. slices with too many zero-valued raw pixels.

    Real EM content practically never has the value 0, so zero pixels mark unimaged regions
    (e.g. missing sections in MICrONS). For 3D patches the zero fraction is computed per z-slice
    and the patch is rejected if any slice exceeds `max_zero_fraction`.
    Optionally chains another sampler (`inner`, e.g. MinInstanceSampler) that is applied to clean
    patches when labels are available.

    Args:
        max_zero_fraction: Maximal fraction of zero-valued pixels allowed per slice.
        inner: Optional sampler called as `inner(x, y)` for patches that pass the artifact check.
    """
    def __init__(self, max_zero_fraction: float = 0.01, inner: Optional[Callable] = None):
        self.max_zero_fraction = max_zero_fraction
        self.inner = inner

    def __call__(self, x, y=None):
        x = np.asarray(x)
        if x.ndim == 3:  # (z, y, x): zero fraction per z-slice
            zero_frac = (x == 0).reshape(x.shape[0], -1).mean(axis=1).max()
        else:  # 2D patch: a single slice
            zero_frac = (x == 0).mean()
        if zero_frac > self.max_zero_fraction:
            return False
        if self.inner is not None and y is not None:
            return self.inner(x, y)
        return True


def get_intensity_augmentations(
    p: float = 0.75,
    norm: Optional[Callable] = None,
    blur_kwargs: Optional[Dict] = None,
    noise_kwargs: Optional[Dict] = None,
) -> Callable:
    """Get the default augmentations for training with affinities.

    The default values for the augmentations are designed for an image with pixel values in range [0, 1].
    By default, a normalization transformation is applied for this reason.

    Args:
        p: The probability for applying the individual intensity transformations.
        norm: The normalization function.
        blur_kwargs: The keyword arguments for `GaussianBlur`.
        noise_kwargs: The keyword arguments for `GaussianNoise`.

    Returns:
        The raw transformation with augmentations.
    """
    if norm == normalize_percentile_to_0_255:
        normalizer = normalize_to_0_255
    else:
        normalizer = normalize

    aug1 = transforms.Compose([
        normalize_percentile_to_0_1,
        transforms.RandomApply([GaussianBlur(**({} if blur_kwargs is None else blur_kwargs))], p=p),
        transforms.RandomApply([AdditiveGaussianNoise(**({} if noise_kwargs is None else noise_kwargs))], p=p)
    ])

    aug2 = None
    return get_raw_transform(normalizer=normalizer, augmentation1=aug1, augmentation2=aug2)


def get_supervised_loader(
    data_paths,
    raw_key,
    label_key,
    ndim,
    patch_shape,
    batch_size,
    n_samples=None,
    rois=None,
    raw_transform=None,
    add_boundary_transform=False,
    add_distance_transform=False,
    add_affinity_transform=False,
    label_dtype=torch.float32,
    max_zero_fraction=None,
):

    if add_boundary_transform:
        label_transform = torch_em.transform.BoundaryTransform(add_binary_target=True)
    elif add_distance_transform:
        label_transform = PerObjectDistanceTransform(
            distances=True,
            boundary_distances=True,
            directed_distances=False,
            foreground=True,
            instances=False,
        )
    elif add_affinity_transform:
        label_transform = torch_em.transform.AffinityTransform(
            offsets=[[-1, 0, 0], [0, -1, 0], [0, 0, -1]]
        )
    else:
        label_transform = torch_em.transform.label.connected_components

    if add_affinity_transform:
        transform = identity_transform  # No geometrical augmentations for affinity transform, since it can mess with directions
        raw_transform = get_intensity_augmentations(p=0.75, norm=raw_transform, blur_kwargs={"sigma": (0.1, 1.0)}, noise_kwargs={})
    else:
        transform = None  # torch_em default

    num_workers = 8

    sampler = torch_em.data.sampler.MinInstanceSampler(min_num_instances=4)
    if max_zero_fraction is not None:
        sampler = ArtifactSliceSampler(max_zero_fraction, inner=sampler)
    loader = torch_em.default_segmentation_loader(
        data_paths,
        raw_key,
        data_paths,
        label_key,
        rois=rois,
        sampler=sampler,
        ndim=ndim,
        batch_size=batch_size,
        patch_shape=patch_shape,
        is_seg_dataset=True,
        raw_transform=raw_transform,
        label_transform=label_transform,
        transform=transform,
        num_workers=num_workers,
        shuffle=True,
        n_samples=n_samples,
        label_dtype=label_dtype,
    )
    return loader


def get_unsupervised_loader(
    data_paths, raw_key, ndim, patch_shape, batch_size, n_samples=None, raw_transform=None,
    max_zero_fraction=None,
):
    if raw_transform is None:
        raw_transform = torch_em.transform.raw.get_raw_transform()  # Standardization only

    n_samples_per_ds = None if n_samples is None else n_samples // len(data_paths)
    datasets = [
        torch_em.data.RawDataset(
            path,
            raw_key,
            patch_shape,
            raw_transform,
            n_samples=n_samples_per_ds,
            ndim=ndim,
            sampler=None if max_zero_fraction is None else ArtifactSliceSampler(max_zero_fraction),
        )
        for path in data_paths
    ]
    ds = torch.utils.data.ConcatDataset(datasets)

    num_workers = 8

    loader = torch_em.segmentation.get_data_loader(
        ds, batch_size=batch_size, num_workers=num_workers, shuffle=True
    )
    return loader