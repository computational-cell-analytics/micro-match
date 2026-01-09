import pooch
from typing import Literal
import torch
import micro_sam
import micro_sam2
import os

from torch_em.model.unetr import UNETR, UNETR3D


def _get_dinov3_checkpoint(model_type: str):
    """Downloads the model checkpoint and returns filepath to it.
    """
    assert isinstance(model_type, str), "Watch out, we need the 'model_type' name."

    # Let's create a cache directory.
    save_directory = os.path.expanduser(pooch.os_cache("micro_match/dinov3_models"))

    # weights are stored on owncloud for now
    urls = {"vit_b": "https://owncloud.gwdg.de/index.php/s/PvTzG3fdo2pnNCz/download"}
    hashes = {"vit_b": "73cec8be7427c8655ceced13ce62f6e20a1fa90d1b4d4a550df17a1144081a7c"}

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


def get_2d_UNETR(
    backbone: Literal["sam", "sam2", "dinov3"] = "sam",
    model_type: str = "vit_b_em_organelles",
    out_channels: int = 1,
):
    if backbone == "sam":
        encoder_checkpoint, model_hash, decoder_path = micro_sam.util._download_sam_model(model_type)
        # FIXME doesn't work with microsam encoder path
        # NOTE also initialize microsam decoder?
        use_sam_stats = True
        use_dino_stats = False
    if backbone == "sam2":
        # FIXME backbone="sam2", model_type="hvit_b"
        encoder_checkpoint = micro_sam2.util._get_checkpoint(model_type)
        use_sam_stats = True
        use_dino_stats = False
    if backbone == "dinov3":
        encoder_checkpoint = _get_dinov3_checkpoint(model_type)
        use_sam_stats = False
        use_dino_stats = True

    model = UNETR(
        img_size=1024,
        backbone=backbone,
        encoder=model_type,
        encoder_checkpoint=encoder_checkpoint,
        out_channels=out_channels,
        resize_input=True,
        final_activation="Sigmoid",
        use_skip_connection=False,
        use_sam_stats=use_sam_stats,
        use_dino_stats=use_dino_stats,
    )

    return model


def get_3d_UNETR(
    backbone: Literal["sam", "sam2", "dinov3"] = "sam2",
    model_type: str = "hvit_b",
    out_channels: int = 1,
):
    if backbone == "sam":
        encoder_checkpoint, model_hash, decoder_path = micro_sam.util._download_sam_model(model_type)
        # FIXME doesn't work with microsam encoder path
        # NOTE also initialize microsam decoder?
        use_sam_stats = True
        use_dino_stats = False
    if backbone == "sam2":
        encoder_checkpoint = micro_sam2.util._get_checkpoint(model_type)
        use_sam_stats = True
        use_dino_stats = False
    if backbone == "dinov3":
        encoder_checkpoint = _get_dinov3_checkpoint(model_type)
        use_sam_stats = False
        use_dino_stats = True

    model = UNETR3D(
        img_size=1024,
        backbone=backbone,
        encoder=model_type,
        encoder_checkpoint=encoder_checkpoint,
        out_channels=out_channels,
        final_activation="Sigmoid",
        use_strip_pooling=False,
        use_skip_connection=False,
        use_sam_stats=use_sam_stats,
        use_dino_stats=use_dino_stats,
    )

    return model


if __name__ == "__main__":
    # Get a dummy image.
    from micro_sam.sample_data import fetch_hela_2d_example_data
    import imageio.v3 as imageio

    print("check 2d model")
    fpath = fetch_hela_2d_example_data(os.getcwd())  # Storing it in current working dir (too lazy to cache it properly)
    image = imageio.imread(fpath).astype("float32")

    model = get_2d_UNETR(backbone="sam2", model_type="hvit_b")
    model.to(micro_sam.util.get_device())

    # Now that we have the model, simply create a tensor out of it and pass it to the model.
    image_tensor = torch.from_numpy(image[None, None]).to(micro_sam.util.get_device())

    features = model.encoder(image_tensor)
    print("Encoder output shape:", features.shape)  # Should be [1, 768, 4, 128, 128]
    breakpoint()
    # Now simply run the model
    outputs = model(image_tensor)

    assert outputs.ndim == 4 and outputs.shape[-2:] == image.shape  # A silly check to make sure alles gut.

    # print("check 3d model")
    # import z5py
    # f = z5py.File("/mnt/lustre-grete/usr/u19382/micro_match/seymour_data/supervised/train/data_block_0.n5", "r")
    # image = f["raw"][:4, :256, :256].astype("float32")
    # print(image.shape)

    # model = get_3d_UNETR(backbone="sam", model_type="vit_b")
    # model.to(micro_sam.util.get_device())

    # image_tensor_3d = torch.from_numpy(image[None, None]).to(micro_sam.util.get_device())

    # # Now simply run the model
    # outputs = model(image_tensor_3d)

    # assert outputs.ndim == 5 and outputs.shape[-3:] == image.shape