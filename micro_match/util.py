import os
import pooch
import warnings
from glob import glob
from typing import Literal
from functools import partial
import numpy as np

import torch
from micro_sam.v1.util import _download_sam_model
from micro_sam.v2.util import FINETUNED_MODELS, _download_finetuned_sam2_model
from micro_sam.v2.util import _get_checkpoint as _get_sam2_checkpoint

from elf.io import open_file
from torch_em.model.unetr import UNETR2D, UNETR3D
from torch_em.model import UNet2d, AnisotropicUNet, HybridUNETR
from torch_em.transform.raw import normalize_percentile, normalize


def get_paths(input_dir, split):
    """Collect the .n5 and .h5 blocks of the given data split."""
    paths = glob(os.path.join(input_dir, split, "*.n5"))
    paths.extend(glob(os.path.join(input_dir, split, "*.h5")))
    return sorted(paths)


def normalize_percentile_to_0_1(raw):
    raw = normalize_percentile(raw)
    if torch.is_tensor(raw):
        return torch.clamp(raw, 0, 1)
    raw = np.clip(raw, 0, 1)
    return raw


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


def _get_checkpoint(backbone, model_type, return_decoder_path=False):

    if backbone == "sam":
        checkpoint_path, _, decoder_path = _download_sam_model(model_type)

    elif backbone == "sam2":
        if model_type in FINETUNED_MODELS:
            checkpoint_path, _, decoder_path = _download_finetuned_sam2_model(model_type)
        else:
            checkpoint_path, decoder_path = _get_sam2_checkpoint(model_type), None

    elif backbone == "dinov2":
        checkpoint_path, decoder_path = _get_dinov2_checkpoint(model_type), None

    elif backbone == "dinov3":
        checkpoint_path, decoder_path = _get_dinov3_checkpoint(model_type), None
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
        warnings.warn("Oopsie daisy. You choose a `micro-sam` or model without pretrained decoder weights.")
        return model

    # Load the pretrained decoder weights.
    decoder_state = torch.load(decoder_path, map_location="cpu")
    # The micro-sam2 Hiera-U decoder files store the weights under 'decoder_state'.
    decoder_state = decoder_state.get("decoder_state", decoder_state)

    # Super hacky way of initializing decoder weights - please don't try this at home.
    unetr_state_dict = model.state_dict()
    for k, v in unetr_state_dict.items():
        # If the key starts with encoder, we don't care about it.
        if k.startswith("encoder"):
            continue

        # HybridUNETR keeps the decoder under 'decoder.', the stored decoder state may not.
        if k not in decoder_state and k.removeprefix("decoder.") in decoder_state:
            decoder_state[k] = decoder_state[k.removeprefix("decoder.")]

        # If the 'out_channels' are different than expected, i.e. 3, we say ciao ciao to it.
        if out_channels != 3 and k.removeprefix("decoder.").startswith("out_conv"):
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


def _get_hiera_u_model(backbone, model_type, out_channels, init_decoder, final_activation, perform_range_checks):
    """Build a HybridUNETR with the SAM2 Hiera encoder and the 'hiera_u' decoder.

    The same model processes 2D images and 3D volumes, so it does not depend on ndim.
    """
    assert backbone == "sam2", f"The 'hiera_u' decoder needs the SAM2 Hiera encoder, got backbone='{backbone}'."
    model = HybridUNETR(
        img_size=1024,
        backbone=backbone,
        encoder=_get_vit_type(model_type),
        decoder="hiera_u",
        encoder_checkpoint=_get_checkpoint(backbone=backbone, model_type=model_type),
        out_channels=out_channels,
        use_sam_stats=True,
        resize_input=True,
        final_activation=final_activation,
        perform_range_checks=perform_range_checks,
    )
    if init_decoder:
        model = _init_microsam_decoder(model, backbone, model_type, out_channels)
    return model


def get_unetr_model(
    ndim: int = 2,
    backbone: Literal["sam", "sam2", "sam3", "dinov2", "dinov3"] = "sam",
    model_type: str = "vit_b_em_organelles",
    out_channels: int = 1,
    init_decoder: bool = False,
    final_activation="Sigmoid",
    decoder: Literal["unetr", "hiera_u"] = "unetr",
):
    if decoder == "hiera_u":
        return _get_hiera_u_model(backbone, model_type, out_channels, init_decoder, final_activation, True)
    assert decoder == "unetr", f"Invalid decoder '{decoder}', choose 'unetr' or 'hiera_u'."

    # Get the model class.
    if ndim == 2:
        model_class = UNETR2D
    elif init_decoder and backbone == "sam2" and model_type in FINETUNED_MODELS:
        # Match the microSAM2 decoder architecture, so that its pretrained weights can be loaded.
        model_class = partial(UNETR3D, use_strip_pooling=True, initial_features=32)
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

    # Init decoder for microSAM model
    if init_decoder and ndim == 2:
        model = _init_microsam_decoder(model, backbone, model_type, out_channels)
    # Init decoder for microSAM2 model
    elif init_decoder and backbone == "sam2" and model_type in FINETUNED_MODELS:
        model = _init_microsam_decoder(model, backbone, model_type, out_channels)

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
    decoder: Literal["unetr", "hiera_u"] = "unetr",
):
    if decoder == "hiera_u":
        return _get_hiera_u_model(backbone, model_type, out_channels, init_decoder, final_activation, False)
    assert decoder == "unetr", f"Invalid decoder '{decoder}', choose 'unetr' or 'hiera_u'."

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