import torch
from torchvision import transforms
import torch_em
from torch_em.transform import get_augmentations
from torch_em.transform.label import PerObjectDistanceTransform


# def weak_augmentations():
#     augmentations = get_augmentations(ndim=2)
#     return augmentations


def weak_augmentations(p: float = 0.75) -> callable:
    ''' geklaut from synapse net'''
    norm = torch_em.transform.raw.standardize
    aug = transforms.Compose([
        norm,
        transforms.RandomApply([torch_em.transform.raw.GaussianBlur()], p=p),
        transforms.RandomApply([torch_em.transform.raw.AdditiveGaussianNoise(
            scale=(0, 0.15), clip_kwargs=False)], p=p
        ),
    ])
    return torch_em.transform.raw.get_raw_transform(normalizer=norm, augmentation1=aug)


def strong_augmentations(p: float = 0.75) -> callable:
    norm = torch_em.transform.raw.standardize
    aug = transforms.Compose([
        norm,
        transforms.RandomApply([torch_em.transform.raw.GaussianBlur()], p=p),
        transforms.RandomApply([torch_em.transform.raw.AdditiveGaussianNoise(
            scale=(0, 0.15), clip_kwargs=False)], p=p
        ),
    ])
    return torch_em.transform.raw.get_raw_transform(normalizer=norm, augmentation1=aug)


def get_supervised_loader(
    data_paths,
    raw_key,
    label_key,
    ndim,
    patch_shape,
    batch_size,
    n_samples,
    rois=None,
    add_boundary_transform=False,
    add_distance_transform=True,
    label_dtype=torch.float32,
):

    if add_boundary_transform:
        label_transform = torch_em.transform.BoundaryTransform(add_binary_target=True)
    elif add_distance_transform:
        label_transform = PerObjectDistanceTransform(  # NOTE: help!
            distances=True,
            boundary_distances=True,
            directed_distances=False,
            foreground=True,
            instances=False,
        )
    else:
        label_transform = torch_em.transform.label.connected_components
    transform = torch_em.transform.Compose(
        torch_em.transform.PadIfNecessary(patch_shape),
        torch_em.transform.get_augmentations(2),
    )
    transform = None

    num_workers = 4 * batch_size
    # num_workers = 0

    sampler = torch_em.data.sampler.MinInstanceSampler(min_num_instances=4)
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
        label_transform=label_transform,
        transform=transform,
        num_workers=num_workers,
        shuffle=True,
        n_samples=n_samples,
        label_dtype=label_dtype,
    )
    return loader


def get_unsupervised_loader(
    data_paths, raw_key, ndim, patch_shape, batch_size, n_samples
):

    raw_transform = torch_em.transform.get_raw_transform()  # Standardization
    augmentations = (weak_augmentations(), strong_augmentations())

    datasets = [
        torch_em.data.RawDataset(
            path,
            raw_key,
            patch_shape,
            raw_transform,
            n_samples=n_samples,
            ndim=ndim,
            augmentations=augmentations,
            micro_match=True,
        )
        for path in data_paths
    ]
    ds = torch.utils.data.ConcatDataset(datasets)

    num_workers = 4 * batch_size
    loader = torch_em.segmentation.get_data_loader(
        ds, batch_size=batch_size, num_workers=num_workers, shuffle=True
    )
    return loader
