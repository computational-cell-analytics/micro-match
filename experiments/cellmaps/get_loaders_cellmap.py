import torch
import torch_em
from torch_em.segmentation import samples_to_datasets

def get_supervised_loader( # from micro_sam.training.util need to add arg
    data_paths,
    raw_key,
    label_key,
    ndim,
    patch_shape,
    batch_size,
    n_samples=None,
    stratify=None,
    rois=None,
    raw_transform=None,
    add_boundary_transform=False,
    add_distance_transform=False,
    add_affinity_transform=False,
    label_dtype=torch.float32,
    sampler=None,
    pre_label_transform=None
):
    # add affinities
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
        label_transform = None
        # label_transform = torch_em.transform.label.connected_components

    num_workers = 4 * batch_size

    if not sampler:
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
        pre_label_transform=pre_label_transform,
        label_transform=label_transform,
        transform=None,  # default transforms
        num_workers=num_workers,
        shuffle=True,
        n_samples=n_samples,
        # In torch_em "balanced_sampler" branch
        stratify=stratify,
        label_dtype=label_dtype,
    )
    return loader

def get_unsupervised_loader(
    data_paths, raw_key, ndim, patch_shape, batch_size, n_samples=None, raw_transform=None
):

    if raw_transform is None:
        raw_transform = torch_em.transform.raw.get_raw_transform()  # Standardization only
    # n_samples across all unsupervised data
    samples_per_ds = (
        [None] * len(data_paths) if n_samples is None else samples_to_datasets(n_samples, data_paths, raw_key)
    )

    datasets = [
        torch_em.data.RawDataset(
            path,
            raw_key,
            patch_shape,
            raw_transform,
            n_samples=samples_per_ds[i],
            ndim=ndim,
        )
        for i, path in enumerate(data_paths)
    ]
    ds = torch.utils.data.ConcatDataset(datasets)

    num_workers = 4 * batch_size

    loader = torch_em.segmentation.get_data_loader(
        ds, batch_size=batch_size, num_workers=num_workers, shuffle=True
    )
    return loader