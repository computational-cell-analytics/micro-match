import os
import pooch
import warnings
from typing import Literal
from functools import partial
from collections import OrderedDict

import torch

import micro_sam
import micro_sam2

from torch_em.model.unetr import UNETR2D, UNETR3D
from torch_em.model import UNet2d, AnisotropicUNet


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


def _get_checkpoint(backbone, model_type):

    if backbone == "sam":  # TODO: decoder weights not managed atm.
        checkpoint_path, _, _ = micro_sam.util._download_sam_model(model_type)
    elif backbone == "sam2":
        checkpoint_path = micro_sam2.util._get_checkpoint(model_type)
    elif backbone == "dinov2":
        checkpoint_path = _get_dinov2_checkpoint(model_type)
    elif backbone == "dinov3":
        checkpoint_path = _get_dinov3_checkpoint(model_type)
    elif backbone == "sam3":
        assert model_type == "vit_pe"
        from micro_sam3.util import _get_checkpoint
        checkpoint_path = _get_checkpoint()
    else:
        raise ValueError()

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


def _get_microsam_decoder(model, backbone, model_type):
    checkpoint_path = _get_checkpoint(
        backbone=backbone,
        model_type=model_type,
    )
    full_state = torch.load(checkpoint_path, map_location="cpu")

    decoder_state = OrderedDict(
        {k: v for k, v in full_state.items() if k.startswith("decoder.")}
    )

    use_conv_transpose = any(
        ".block." in k
        for k in decoder_state.keys()
        if k.startswith("decoder.samplers")
    )

    if hasattr(model, "use_conv_transpose"):
        model.use_conv_transpose = use_conv_transpose
    else:
        try:
            model.decoder.use_conv_transpose = use_conv_transpose
        except Exception:
            warnings.warn(
                "Could not set `use_conv_transpose` on the model, "
                "decoder up-sampling mode will stay as the default."
            )

    model_state = model.state_dict()
    for key, _ in model_state.items():
        if key.startswith("encoder"):
            continue

        if key not in decoder_state:
            raise RuntimeError(
                f"Required decoder key '{key}' not present in the checkpoint."
            )
        model_state[key] = decoder_state[key]
    model.load_state_dict(model_state)

    return model


def get_unetr_model(
    ndim: int = 2,
    backbone: Literal["sam", "sam2", "sam3", "dinov3"] = "sam",
    model_type: str = "vit_b_em_organelles",
    out_channels: int = 1,
    init_decoder: bool = True,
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
        final_activation="Sigmoid",
        use_skip_connection=False,
        use_conv_transpose=False,
        use_sam_stats="sam" in backbone,
        use_dino_stats="dino" in backbone,
        embed_dim=_get_embed_dim(backbone=backbone),
    )

    # if init_decoder and ndim == 2:
    #     model = _get_microsam_decoder(model, backbone, model_type)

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
