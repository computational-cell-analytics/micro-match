import torch
import torch_em
from torch_em.segmentation import samples_to_datasets
import os
import warnings
import numpy as np
from typing import List, Union, Tuple, Optional, Any, Callable
from elf.wrapper import RoiWrapper
from torch_em.util import ensure_tensor_with_channels, ensure_patch_shape, load_data, validate_roi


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
        raw_transform=None,
        orig_spacing_list = None,
        rescale_transform = None,
        target_spacing = None
):

    if raw_transform is None:
        raw_transform = torch_em.transform.raw.get_raw_transform()  # Standardization only
    # n_samples across all unsupervised data

    if stratify is None:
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
        # torch_em.data.RawDataset(
        RawDataset(
            path,
            raw_key,
            patch_shape,
            raw_transform,
            n_samples=samples_per_ds[i],
            ndim=ndim,
            orig_spacing = orig_spacing_list[i],
            rescale_transform = rescale_transform,
            target_spacing = target_spacing
        )
        for i, path in enumerate(data_paths)
    ]
    ds = torch.utils.data.ConcatDataset(datasets)

    num_workers = 4 * batch_size

    loader = torch_em.segmentation.get_data_loader(
        ds, batch_size=batch_size, num_workers=num_workers, shuffle=True
    )
    return loader

class RawDataset(torch.utils.data.Dataset):

    max_sampling_attempts = 500

    @staticmethod
    def compute_len(shape, patch_shape):
        return int(
            np.prod([
                float(sh / psh)
                for sh, psh in zip(shape, patch_shape)
            ])
        )

    def __init__(
        self,
        raw_path,
        raw_key,
        patch_shape,
        raw_transform=None,
        transform=None,
        roi=None,
        dtype=torch.float32,
        n_samples=None,
        sampler=None,
        ndim=None,
        with_channels=False,
        augmentations=None,
        orig_spacing=None,
        target_spacing=None,
        rescale_transform=None,
    ):

        self.raw_path = raw_path
        self.raw_key = raw_key
        self.patch_shape = tuple(patch_shape)

        self.raw = (
            load_data(raw_path)
            if raw_path.endswith(".tif")
            else load_data(raw_path, raw_key)
        )

        self._with_channels = with_channels

        if roi is not None:
            shape = (
                self.raw.shape[1:]
                if with_channels
                else self.raw.shape
            )

            roi = validate_roi(
                roi,
                shape,
                patch_shape
            )

            self.raw = (
                RoiWrapper(
                    self.raw,
                    (slice(None),) + roi
                )
                if with_channels
                else RoiWrapper(
                    self.raw,
                    roi
                )
            )

        self.shape = (
            self.raw.shape[1:]
            if with_channels
            else self.raw.shape
        )

        self.roi = roi

        self._ndim = (
            len(self.shape)
            if ndim is None
            else ndim
        )

        assert self._ndim in (2, 3, 4)

        assert len(self.patch_shape) in (
            self._ndim,
            self._ndim + 1,
        )

        self.raw_transform = raw_transform
        self.transform = transform
        self.sampler = sampler
        self.dtype = dtype

        self.orig_spacing = orig_spacing
        self.target_spacing = target_spacing
        self.rescale_transform = rescale_transform

        self.sample_shape = self._compute_sample_shape()

        self._len = (
            self.compute_len(
                self.shape,
                self.sample_shape
            )
            if n_samples is None
            else n_samples
        )

        if augmentations is not None:
            assert len(augmentations) == 2

        self.augmentations = augmentations

        self.trafo_halo = None

    def __len__(self):
        return self._len

    @property
    def ndim(self):
        return self._ndim

    def _compute_sample_shape(self):

        if (
            self.orig_spacing is None
            or self.target_spacing is None
        ):
            return self.patch_shape

        return tuple(
            max(
                1,
                int(
                    round(
                        self.patch_shape[i]
                        * self.target_spacing[i]
                        / self.orig_spacing[i]
                    )
                ),
            )
            for i in range(self._ndim)
        )

    def _sample_bounding_box(self):

        starts = []

        for sh, psh in zip(
            self.shape,
            self.sample_shape,
        ):
            starts.append(
                np.random.randint(
                    0,
                    sh - psh + 1
                )
                if sh > psh
                else 0
            )

        return tuple(
            slice(
                s,
                s + psh,
            )
            for s, psh in zip(
                starts,
                self.sample_shape,
            )
        )

    def _load_raw(self, bb):

        return (
            self.raw[
                (slice(None),) + bb
            ]
            if self._with_channels
            else self.raw[bb]
        )

    def _sample_raw(self):

        for attempt in range(
            self.max_sampling_attempts
        ):

            bb = self._sample_bounding_box()

            raw = self._load_raw(bb)

            raw = ensure_patch_shape(
                raw=raw,
                labels=None,
                patch_shape=self.sample_shape,
                have_raw_channels=self._with_channels,
            )

            if (
                self.sampler is None
                or self.sampler(raw)
            ):
                return raw

        raise RuntimeError(
            "Could not sample valid patch"
        )

    def _get_sample(self):

        raw = self._sample_raw()

        if (
            self.rescale_transform
            is not None
            and self.orig_spacing
            is not None
            and self.target_spacing
            is not None
        ):

            raw = self.rescale_transform(
                raw,
                self.orig_spacing,
                self.target_spacing,
            )

        raw = ensure_patch_shape(
            raw=raw,
            labels=None,
            patch_shape=self.patch_shape,
            have_raw_channels=self._with_channels,
        )

        if len(self.patch_shape) == self._ndim + 1:

            squeeze_dim = (
                1
                if self._with_channels
                else 0
            )

            raw = raw.squeeze(
                squeeze_dim
            )

        return raw

    def crop(self, tensor):

        bb = self.inner_bb

        if tensor.ndim > len(bb):

            bb = (
                tensor.ndim
                - len(bb)
            ) * (
                slice(None),
            ) + bb

        return tensor[bb]

    def __getitem__(self, index):

        raw = self._get_sample()

        if self.raw_transform is not None:
            raw = self.raw_transform(raw)

        if self.transform is not None:

            raw = self.transform(raw)

            if isinstance(
                raw,
                list,
            ):
                raw = raw[0]

            if (
                self.trafo_halo
                is not None
            ):
                raw = self.crop(raw)

        raw = ensure_tensor_with_channels(
            raw,
            ndim=self._ndim,
            dtype=self.dtype,
        )

        if (
            self.augmentations
            is not None
        ):

            aug1, aug2 = (
                self.augmentations
            )

            return (
                aug1(raw),
                aug2(raw),
            )

        return raw

    def __getstate__(self):

        state = (
            self.__dict__.copy()
        )

        del state["raw"]

        return state

    def __setstate__(
        self,
        state,
    ):

        try:

            raw = (
                load_data(
                    state["raw_path"]
                )
                if state[
                    "raw_path"
                ].endswith(
                    ".tif"
                )
                else load_data(
                    state["raw_path"],
                    state["raw_key"],
                )
            )

            if (
                state["roi"]
                is not None
            ):

                raw = (
                    RoiWrapper(
                        raw,
                        (
                            slice(None),
                        )
                        + state["roi"],
                    )
                    if state[
                        "_with_channels"
                    ]
                    else RoiWrapper(
                        raw,
                        state["roi"],
                    )
                )

            state["raw"] = raw

        except Exception:

            warnings.warn(
                "Dataset deserialization failed"
            )

            state["raw"] = None

        self.__dict__.update(
            state
        )