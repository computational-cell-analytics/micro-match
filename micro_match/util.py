import os

import numpy as np
import pooch
import warnings
from typing import Literal
from functools import partial
import torch

import micro_sam
from micro_sam.v2.util import _get_checkpoint as _get_sam2_checkpoint

from torch_em.model.unetr import UNETR2D, UNETR3D
from torch_em.model import UNet2d, AnisotropicUNet
from torch_em.transform.raw import normalize_percentile, normalize

def normalize_percentile_to_0_1(raw):
    raw = normalize_percentile(raw)
    if torch.is_tensor(raw):
        return torch.clamp(raw, 0, 1)
    raw = np.clip(raw, 0, 1)
    return raw

def normalize_to_0_1(raw):
    return normalize_percentile_to_0_1(raw)

def normalize_percentile_to_0_255(raw):
    raw = normalize_percentile_to_0_1(raw)
    raw = raw * 255.0
    return raw

def normalize_to_0_255(raw):
    raw = normalize(raw)
    raw = raw * 255.0
    return raw

def get_raw_transform(backbone):
    if backbone in ("sam2", "dinov2", "dinov3"):
        raw_transform = normalize_percentile_to_0_1
        clip_max = 1
    elif backbone is not None:
        raw_transform = normalize_percentile_to_0_255
        clip_max = 255
    else:
        raw_transform = normalize_percentile_to_0_1
        clip_max = 1
    return (raw_transform, clip_max)

def _get_dinov2_checkpoint(model_type: str):
    """Downloads the model checkpoints and returns filepath to it.
    """
    assert isinstance(model_type, str), "Watch out, we need the 'model_type' name."

    # Let's create a cache directory.
    save_directory = os.path.expanduser(pooch.os_cache("micro_match/dinov2_models"))

    # The weights are stored on owncloud for now
    urls = {"vit_b": "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth"}
    hashes = {"vit_b": "0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73"}

    # Make an explicit check
    assert model_type in urls, "Oops, seems like the specific DINOv2 model is not worked out atm."

    # Download the model weights
    pooch.retrieve(
        url=urls[model_type],
        known_hash=hashes[model_type],
        fname=model_type,
        path=save_directory,
        progressbar=True,
    )

    # Get the checkpoint path
    checkpoint_path = os.path.join(save_directory, model_type)

    return checkpoint_path


def _get_dinov3_checkpoint(model_type: str):
    """Downloads the model checkpoint and returns filepath to it.
    """
    assert isinstance(model_type, str), "Watch out, we need the 'model_type' name."

    # Let's create a cache directory.
    save_directory = os.path.expanduser(pooch.os_cache("micro_match/dinov3_models"))

    # The weights are stored on owncloud for now
    urls = {"vit_b": "https://owncloud.gwdg.de/index.php/s/PvTzG3fdo2pnNCz/download"}
    hashes = {"vit_b": "73cec8be7427c8655ceced13ce62f6e20a1fa90d1b4d4a550df17a1144081a7c"}

    # Make an explicit check
    assert model_type in urls, "Oops, seems like the specific DINOv3 model is not stored on OwnCloud."

    # Download the model weights
    pooch.retrieve(
        url=urls[model_type],
        known_hash=hashes[model_type],
        fname=model_type,
        path=save_directory,
        progressbar=True,
    )

    # Get the checkpoint path
    checkpoint_path = os.path.join(save_directory, model_type)

    return checkpoint_path

def _get_microsam2_checkpoint(model_type: str, cache_dir=None):
    """Download MicroSAM2 weights and split into encoder/decoder checkpoints.

    Args:
        cache_dir: Directory to cache the weights. Defaults to the micro_sam
            pooch cache (``~/.cache/micro_sam/v2/models`` or OS equivalent).

    Returns:
        Absolute path to the cached model file.
    """
    if cache_dir is None:
        cache_dir = os.path.expanduser(pooch.os_cache("micro_match/microsam2_models"))

    urls = {"hvit_t_em_organelles": "https://owncloud.gwdg.de/index.php/s/kMxqsRL1FG9pslC/download"}
    hashes = {"hvit_t_em_organelles": "a34b4a4e9360d48eafe7995438610bf656325acae71cd1f3f512e236511b212e"}

    full_checkpoint = pooch.retrieve(
        url=urls[model_type],
        known_hash=hashes[model_type],
        fname=model_type,
        path=cache_dir,
        progressbar=True,
    )

    encoder_path = os.path.join(cache_dir, f"{model_type}_encoder.pt")
    decoder_path = os.path.join(cache_dir, f"{model_type}_decoder.pt")

    if not (os.path.exists(encoder_path) and os.path.exists(decoder_path)):
        state = torch.load(
            full_checkpoint,
            map_location="cpu",
            weights_only=True,
        )
        encoder_state = {
            k.removeprefix("encoder."): v
            for k, v in state.items()
            if k.startswith("encoder.")
        }
        decoder_state = {
            k: v
            for k, v in state.items()
            if (
                not k.startswith("encoder.")
                and not k.startswith("out_conv")
            )
        }

        torch.save(encoder_state, encoder_path)
        torch.save(decoder_state, decoder_path)

    return encoder_path, decoder_path


def _get_checkpoint(backbone, model_type, return_decoder_path=False):

    if return_decoder_path:  # Get the decoder weights from micro-sam.
        _, _, decoder_path = micro_sam.util._download_sam_model(model_type)

    if backbone == "sam":
        checkpoint_path, _, _ = micro_sam.util._download_sam_model(model_type)

    elif backbone.startswith("sam2"): # includes sam2.0, sam2.1, sam2
        if model_type == 'hvit_t_em_organelles': # Not yet in the zoo
            checkpoint_path, _ = _get_microsam2_checkpoint(model_type)
        else:
            checkpoint_path = _get_sam2_checkpoint(model_type)

    elif backbone == "dinov2":
        checkpoint_path = _get_dinov2_checkpoint(model_type)

    elif backbone == "dinov3":
        checkpoint_path = _get_dinov3_checkpoint(model_type)
    # elif backbone == "sam3":
    #     assert model_type == "vit_pe"
    #     import micro_sam3
    #     checkpoint_path = micro_sam3.util._get_checkpoint()
    else:
        raise ValueError()

    if return_decoder_path:
        return checkpoint_path, decoder_path
    else:
        return checkpoint_path


def _get_embed_dim(backbone):
    embed_dim = None

    if backbone == "sam2":
        embed_dim = 256
    elif backbone in ["sam", "dinov2", "dinov3"]:
        embed_dim = 768
    elif backbone == "sam3":
        embed_dim = 1024

    return embed_dim


def _get_vit_type(model_type: str) -> str:
    if model_type is None:
        return model_type
    else:
        parts = model_type.split("_")
        model_type = "_".join(parts[:2])
        return model_type


def _init_microsam_decoder(model, backbone, model_type, out_channels):
    # Get the micro-sam decoder path
    _, decoder_path = _get_checkpoint(backbone=backbone, model_type=model_type, return_decoder_path=True)

    if decoder_path is None:
        warnings.warn("Oopsie daisy. You choose a `micro-sam` model without pretrained decoder weights.")
        return model

    # Load the pretrained decoder weights.
    decoder_state = torch.load(decoder_path, map_location="cpu")

    # Super hacky way of initializing decoder weights - please don't try this at home.
    unetr_state_dict = model.state_dict()
    for k, v in unetr_state_dict.items():
        # If the key starts with encoder, we don't care about it.
        if k.startswith("encoder"):
            continue

        # If the 'out_channels' are different than expected, i.e. 3, we say ciao ciao to it.
        if out_channels != 3 and k.startswith("out_conv"):
            warnings.warn(f"Seems like output channels are different than 'micro-sam'. Hence, we reinitialize '{k}'.")
            unetr_state_dict[k] = v
            continue

        # If it's some weird parameters, we don't care about them too.
        if k not in decoder_state:
            warnings.warn(f"Could not find '{k}' in the pretrained decoder state dict. Hence, we reinitialize '{k}.")
            unetr_state_dict[k] = v
            continue

        # If the parameter shapes mismatch, we don't care about them either.
        if decoder_state[k].shape != v.shape:
            warnings.warn(f"There's a shape mismatch for '{k}'. Hence, we reinitialize '{k}'.")
            unetr_state_dict[k] = v
            continue

        # Keep the expected decoder weights.
        unetr_state_dict[k] = decoder_state[k]

    model.load_state_dict(unetr_state_dict)

    return model

def _init_sam2_decoder(model, checkpoint_path, out_channels):
    """
    Initialize decoder weights from a pretrained SAM2/UNETR checkpoint.

    Encoder weights are ignored.
    Final output layer (`out_conv`) is always kept randomly initialized
    to support arbitrary `out_channels`.
    """

    decoder_state = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    model_state = model.state_dict()
    load_state = {}

    for k, v in model_state.items():

        if k.startswith("encoder"):
            continue

        # segmentation head random
        if k.startswith("out_conv"):
            warnings.warn(
                f"Keeping '{k}' randomly initialized "
                f"(out_channels={out_channels})."
            )
            continue

        # Missing in checkpoint
        if k not in decoder_state:
            warnings.warn(
                f"'{k}' not found in checkpoint → keeping random init."
            )
            continue

        # Shape mismatch
        if decoder_state[k].shape != v.shape:
            warnings.warn(
                f"Shape mismatch for '{k}' "
                f"{decoder_state[k].shape} != {v.shape} "
                f"→ keeping random init."
            )
            continue

        load_state[k] = decoder_state[k]

    missing, unexpected = model.load_state_dict(load_state, strict=False)

    loaded = sum(p.numel() for k, p in load_state.items())
    print(f"Loaded {loaded:,} decoder parameters from checkpoint.")

    if unexpected:
        warnings.warn(f"Unexpected checkpoint keys: {unexpected}")

    return model


def get_unetr_model(
    ndim: int = 2,
    backbone: Literal["sam", "sam2", "sam3", "dinov2", "dinov3"] = "sam",
    model_type: str = "vit_b_em_organelles",
    out_channels: int = 1,
    init_decoder: bool = False,
    final_activation="Sigmoid",
):
    # Get the model class.
    if ndim == 2:
        model_class = UNETR2D
    else:
        model_class = partial(UNETR3D, use_strip_pooling=False)

    # Load the model
    model = model_class(
        img_size=518 if backbone == "dinov2" else 1024,
        backbone=backbone,
        encoder=_get_vit_type(model_type),
        encoder_checkpoint=_get_checkpoint(backbone=backbone, model_type=model_type),
        out_channels=out_channels,
        resize_input=True,
        final_activation=final_activation,
        use_skip_connection=False,
        use_conv_transpose=False,
        use_sam_stats="sam" in backbone,
        use_dino_stats="dino" in backbone,
        embed_dim=_get_embed_dim(backbone=backbone),
    )

    if init_decoder and ndim == 2:
        model = _init_microsam_decoder(model, backbone, model_type, out_channels)
    # Init decoder for microSAM2 model
    if init_decoder and backbone == "sam2" and model_type == "hvit_t_em_organelles": # Init decoder for
        _, decoder_checkpoint = _get_microsam2_checkpoint(model_type)
        model = _init_sam2_decoder(model,
                                   decoder_checkpoint,
                                   out_channels)

    return model


def get_unet_model(
    ndim,
    out_channels,
    initial_features=32,
    final_activation="Sigmoid",
):
    # Get the model class.
    if ndim == 2:
        model_class = UNet2d
    else:
        scale_factors = [[1, 2, 2], [2, 2, 2], [2, 2, 2], [2, 2, 2]]
        model_class = partial(AnisotropicUNet, scale_factors=scale_factors)

    model = model_class(
        in_channels=1,
        out_channels=out_channels,
        initial_features=initial_features,
        final_activation=final_activation,
    )
    return model


def get_unetr_model_wo_range_checks(
    ndim: int = 2,
    backbone: Literal["sam", "sam2", "sam3", "dinov2", "dinov3"] = "sam",
    model_type: str = "vit_b_em_organelles",
    out_channels: int = 1,
    init_decoder: bool = False,
    final_activation="Sigmoid",
):
    # Get the model class.
    if ndim == 2:
        model_class = UNETR2D
    else:
        model_class = partial(UNETR3D, use_strip_pooling=False)

    # Load the model
    model = model_class(
        img_size=518 if backbone == "dinov2" else 1024,
        backbone=backbone,
        encoder=_get_vit_type(model_type),
        encoder_checkpoint=_get_checkpoint(backbone=backbone, model_type=model_type),
        out_channels=out_channels,
        resize_input=True,
        final_activation=final_activation,
        use_skip_connection=False,
        use_conv_transpose=False,
        use_sam_stats="sam" in backbone,
        use_dino_stats="dino" in backbone,
        embed_dim=_get_embed_dim(backbone=backbone),
        perform_range_checks=False,
    )

    if init_decoder and ndim == 2:
        model = _init_microsam_decoder(model, backbone, model_type, out_channels)

    return model