import os
from typing import Optional

import imageio.v3 as imageio

import torch

from micro_sam import util
from micro_sam.instance_segmentation import get_unetr
from micro_sam.sample_data import fetch_hela_2d_example_data


def get_micro_sam_model(
    model_type: str = "vit_b_lm",
    checkpoint_path: Optional[str] = None,
    out_channels: int = 3,
):
    """Returns the MicroSAM model in form of SAM-UNETR model.

    Construction: It is a pretrained vision transformer as image encoder + additional
    convolutional decoder stacked on top, without any skip connections.
    Depending on the choice of model, the decoder is pretrained
    (i.e. for models 'vit_b_lm' and 'vit_b_em_organelles') or randomly
    initialized (i.e. for SAM models - 'vit_b').
    """
    # Get the MicroSAM model.
    predictor, state = util.get_sam_model(
        model_type=model_type,
        checkpoint_path=checkpoint_path,
        return_state=True,
    )

    # Get the UNETR-style model
    model = get_unetr(
        image_encoder=predictor.model.image_encoder,
        decoder_state=state.get("decoder_state", None),
        out_channels=out_channels,
        # flexible_load_checkpoint=(out_channels != 3),
    )

    return model


def get_micro_dinov3_model():
    """Returns the DINOv3 model in form of a DINO-UNETR model.

    NOTE: I just call it MicroDINO because why not ;)

    TODO: Still waiting on CP to merge DINOv3.

    Construction: Same as MicroSAM (pretrained DINO encoder + conv. decoder)
    """
    raise NotImplementedError


def main():

    # Get a dummy image.
    fpath = fetch_hela_2d_example_data(os.getcwd())  # Storing it in current working dir (too lazy to cache it properly)
    image = imageio.imread(fpath)

    # Get the model (uncomment the one you want)
    backbone = "dinov3"  # or choose 'dinov3' as other option.
    if backbone == "sam":
        model = get_micro_sam_model(
            model_type="vit_b_lm",
        )
    elif backbone == "dinov3":
        model = get_micro_dinov3_model(
            model_type=""
        )
    else:
        raise ValueError("Something is kaput.")

    # Now that we have the model, simply create a tensor out of it and pass it to the model.
    image_tensor = torch.from_numpy(image[None, None]).to(util.get_device())

    # Now simply run the model
    outputs = model(image_tensor)

    assert outputs.ndim == 4 and outputs.shape[-2:] == image.shape  # A silly check to make sure alles gut.


if __name__ == "__main__":
    main()
