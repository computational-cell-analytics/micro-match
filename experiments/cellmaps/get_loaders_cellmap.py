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
    label_transform=None,
    label_dtype=torch.float32,
    sampler=None,
    transform = None,
    pre_label_transform=None
):

    num_workers = 4 * batch_size
    label_transform = None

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
        raw_transform=raw_transform, #default = standardize
        pre_label_transform=pre_label_transform,
        label_transform=label_transform,
        transform=transform,  # default augmentations transform for the 3d data implemented, applied after sampling
        num_workers=num_workers,
        shuffle=True,
        n_samples=n_samples,
        # In torch_em "balanced_sampler" branch
        stratify=stratify,
        label_dtype=label_dtype,
    )
    return loader

def get_unsupervised_loader(
    data_paths, raw_key, ndim, patch_shape, batch_size, n_samples=None, stratify=None,
        raw_transform=None
):

    if raw_transform is None:
        raw_transform = torch_em.transform.raw.get_raw_transform()  # Standardization only
    # n_samples across all unsupervised data

    if stratify_col is None:
        samples_per_ds = (
            [None] * len(data_paths) if n_samples is None else samples_to_datasets(n_samples, data_paths, raw_key)
        )
    elif n_samples != None:
        print('Stratified data split')
        samples_per_ds = samples_to_datasets(n_samples, data_paths, raw_key,
                                            split="stratified",
                                            stratification_list = stratify,
                                            patch_shape= patch_shape)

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