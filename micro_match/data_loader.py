import torch
import torch_em
import torch_em.self_training as self_training

from supervised_training import get_model, get_supervised_loader
from torchvision import transforms


def get_supervised_loader(
    data_paths,
    raw_key,
    label_key,
    patch_shape,
    batch_size,
    root,
    n_samples,
    rois=None,
    add_boundary_transform=True,
    label_dtype=torch.float32,
):

    if add_boundary_transform:
        label_transform = torch_em.transform.BoundaryTransform(add_binary_target=True)
    else:
        label_transform = torch_em.transform.label.connected_components
    transform = torch_em.transform.Compose(
        torch_em.transform.PadIfNecessary(patch_shape),
        torch_em.transform.get_augmentations(3),
    )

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



def get_unsupervised_loader(paths, raw_key, patch_shape, batch_size, n_samples):
    roi = None

    raw_transform = torch_em.transform.get_raw_transform()  # Standardization
    transform = torch_em.transform.get_augmentations(ndim=3)  # Flips

    # augmentations = (weak_augmentations(), weak_augmentations())
    datasets = [
        torch_em.data.RawDataset(
            path,
            raw_key,
            patch_shape,
            raw_transform,
            transform,
            augmentations=None,
            roi=roi,
        )
        for path in paths
    ]
    ds = torch.utils.data.ConcatDataset(datasets)

    num_workers = 4 * batch_size
    loader = torch_em.segmentation.get_data_loader(
        ds, batch_size=batch_size, num_workers=num_workers, shuffle=True
    )
    return loader