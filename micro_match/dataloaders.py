import torch
import torch_em
import kornia.augmentation as K
from torch_em.transform.augmentation import KorniaAugmentationPipeline
from torch_em.transform.label import PerObjectDistanceTransform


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
        transform = KorniaAugmentationPipeline(
            K.RandomGaussianBlur(kernel_size=(3, 3), sigma=(0.1, 1.0), p=0.5),
            K.RandomGaussianNoise(mean=0.0, std=0.1, p=0.5),
        )
    else:
        transform = None  # torch_em default

    num_workers = 4 * batch_size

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
    data_paths, raw_key, ndim, patch_shape, batch_size, n_samples=None, raw_transform=None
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
        )
        for path in data_paths
    ]
    ds = torch.utils.data.ConcatDataset(datasets)

    num_workers = 4 * batch_size

    loader = torch_em.segmentation.get_data_loader(
        ds, batch_size=batch_size, num_workers=num_workers, shuffle=True
    )
    return loader
