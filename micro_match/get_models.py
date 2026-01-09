import os
import pooch
from typing import Optional, Literal

import imageio.v3 as imageio

import torch

from torch_em.model.unetr import UNETR, UNETR3D

from micro_sam import util
from micro_sam.instance_segmentation import get_unetr
from micro_sam.sample_data import fetch_hela_2d_example_data


# get_UNETR2d(encoder=[microsam, sam2, ...])
# get_UNETR3d(encoder=[microsam, sam2, ...])


def _get_dino_checkpoints(model_type: str):
    """Downloads the model checkpoint and returns filepath to it.

    NOTE: I do this because the weights are not open and need some
    download after form submissions, etc.
    I'll host it for us locally on owncloud for simplicity.
    """
    assert isinstance(model_type, str), "Watch out, we need the 'model_type' name."

    # Let's create a cache directory.
    save_directory = os.path.expanduser(pooch.os_cache("micro_match/dinov3_models"))

    # HACK: These weights are stored on owncloud for now.
    urls = {
        "vit_b": "https://owncloud.gwdg.de/index.php/s/PvTzG3fdo2pnNCz/download",
        # TODO: Add other models later, ich bin lazy!
    }

    hashes = {
        "vit_b": "73cec8be7427c8655ceced13ce62f6e20a1fa90d1b4d4a550df17a1144081a7c",
        # TODO: Add other model-hashes later, ich bin lazy hier auch!
    }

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


def get_micro_sam_model(
    model_type: str = "vit_b_em_organelles",
    load_decoder: bool = False,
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

    if load_decoder:
        decoder_state = state.get("decoder_state", None)
    else:
        decoder_state = None

    # Get the UNETR-style model
    model = get_unetr(
        image_encoder=predictor.model.image_encoder,
        decoder_state=decoder_state,
        out_channels=out_channels,
    )

    return model


def get_2d_UNETR(
    backbone: Literal["sam", "sam2", "dinov2", "dinov3"] = "sam",
    model_type: str = "vit_b",  #"vit_b_em_organelles",
    micro_sam: bool = False,
    load_micro_sam_decoder: bool = False,
    checkpoint_path: Optional[str] = None,
    out_channels: int = 1,
):

    if micro_sam:
        predictor, state = util.get_sam_model(
            model_type=model_type,
            checkpoint_path=checkpoint_path,
            return_state=True,
            )
        model_type = predictor.model.image_encoder

    model = UNETR(
        backbone=backbone,
        encoder=model_type,
        encoder_checkpoint=checkpoint_path,
        decoder=None,
        out_channels=out_channels,
        img_size=1024,
        final_activation="Sigmoid",
        use_strip_pooling=False,
        use_skip_connection=False,
    )

    # if possible, load microsam decoder weights
    if load_micro_sam_decoder:
        assert micro_sam == True, "cannot load pre-trained decoder, because it's no micro_sam model"
        decoder_state = state.get("decoder_state", None)
        unetr_state_dict = model.state_dict()
        for k, v in unetr_state_dict.items():
            if not k.startswith("encoder"):
                if k not in decoder_state:
                    raise RuntimeError(f"The parameters for '{k}' could not be found.")
                unetr_state_dict[k] = decoder_state[k]

        model.load_state_dict(unetr_state_dict)

    return model


def get_3d_UNETR(
    backbone: Literal["sam", "sam2", "dinov2", "dinov3"] = "sam",
    model_type: str = "hvit_b",
    checkpoint_path: Optional[str] = None,
    out_channels: int = 1,
):

    if backbone == "dinov3" and checkpoint_path is None:
        checkpoint_path = _get_dino_checkpoints(model_type)

    model = UNETR3D(
        backbone=backbone,
        encoder=model_type,
        encoder_checkpoint=checkpoint_path,
        decoder=None,
        out_channels=out_channels,
        img_size=1024,
        final_activation="Sigmoid",
        use_strip_pooling=False,
        use_skip_connection=False,
    )

    return model





# def get_micro_sam2_model(
#     model_type: str = "hvit_b",
#     checkpoint_path: Optional[str] = None,
#     out_channels: int = 1,
#     use_strip_pooling: bool = False,  # NOTE: Let's not worry too much about this parameter rn.
# ):
#     """Returns the MicroSAM2 model in form of SAM2-UNETR model.

#     Construction: It is a pretrained vision transformer as the image encoder, running
#     over 3d inputs in a 2d format and stacks all feature representations together +
#     additional convolutional decoder stacked on top, without any skip connections.
#     The decoders are not pretrained in this model (yet), hence randomly initialized.
#     """
#     model = UNETR3D(
#         encoder=model_type,
#         backbone="sam2",  # NOTE: Hard-coded atm, could be replaced by other transformers adopted in torch-em.
#         out_channels=out_channels,
#         img_size=1024,  # NOTE: Expose this later to play with for DINOv3?
#         final_activation="Sigmoid",  # NOTE: Hard-coded atm.
#         checkpoint_path=checkpoint_path,
#         use_strip_pooling=use_strip_pooling,
#         use_skip_connection=False,
#     )

#     return model





def get_micro_dinov3_model(
    model_type: str = "vit_b",
    checkpoint_path: Optional[str] = None,
    out_channels: int = 3,
):
    """Returns the DINOv3 model in form of a DINO-UNETR model.

    NOTE: I just call it MicroDINO because why not ;)

    Construction: Same as MicroSAM (pretrained DINO encoder + conv. decoder).
    The only difference is, for this model, there's only a pretrained encoder.
    The decoder is initialized from scratch.
    """
    # Get the UNETR-style model with DINO-encoder.
    model = UNETR(
        img_size=1024,  # NOTE: This number could be smaller, matching DINOv3 resolution.
        backbone="dinov3",
        encoder=model_type,
        out_channels=out_channels,
        resize_input=True,
        final_activation="Sigmoid",
        use_skip_connection=False,
        use_dino_stats=True,
        encoder_checkpoint=_get_dino_checkpoints(model_type) if checkpoint_path is None else checkpoint_path,
    )
    model.to(util.get_device())

    return model


def main():

    # Get a dummy image.
    fpath = fetch_hela_2d_example_data(os.getcwd())  # Storing it in current working dir (too lazy to cache it properly)
    image = imageio.imread(fpath).astype("float32")

    # Get the model (uncomment the one you want)
    # backbone = "sam"  # or choose 'dinov3' as other option.
    # if backbone == "sam":
    #     model = get_micro_sam_model(
    #         model_type="vit_b_lm",
    #     )
    # elif backbone == "dinov3":
    #     model = get_micro_dinov3_model(
    #         model_type="vit_b"
    #     )
    # else:
    #     raise ValueError("Something is kaput.")

    model = get_2d_UNETR()

    # Now that we have the model, simply create a tensor out of it and pass it to the model.
    image_tensor = torch.from_numpy(image[None, None]).to(util.get_device())

    # Now simply run the model
    outputs = model(image_tensor)
    breakpoint()
    assert outputs.ndim == 4 and outputs.shape[-2:] == image.shape  # A silly check to make sure alles gut.


if __name__ == "__main__":
    main()

import os
import pooch
from typing import Optional, Literal

import imageio.v3 as imageio

import torch

from torch_em.model.unetr import UNETR, UNETR3D

from micro_sam import util
from micro_sam.instance_segmentation import get_unetr
from micro_sam.sample_data import fetch_hela_2d_example_data


def get_sam_model(model_type, out_channels, ndim: int = 2) -> torch.nn.Module:
    if ndim == 2:
        predictor = util.get_sam_model(model_type=model_type)
        # NOTE: random decoder weights; could also use microsam decoder, not implemented yet

        model = UNETR(
            backbone="sam",
            encoder=predictor.model.image_encoder,
            out_channels=out_channels,
            use_sam_stats=True,
            final_activation="Sigmoid",
            use_skip_connection=False,
        )
    elif ndim == 3:
        model = UNETR3D(
            backbone="sam",
            encoder=model_type,
            encoder_checkpoint=None,  # FIXME: add encoder checkpoint
            out_channels=out_channels,
            final_activation="Sigmoid",
            use_strip_pooling=False,
            use_skip_connection=False,
        )

    return model


def get_sam2_model(model_type, out_channels, ndim: int = 2) -> torch.nn.Module:
    if ndim == 2:
        model = UNETR(
            backbone="sam2",
            encoder=model_type,
            out_channels=out_channels,
            use_sam_stats=True,
            final_activation="Sigmoid",
            use_skip_connection=False,
        )
    elif ndim == 3:
        model = UNETR3D(
            backbone="sam2",
            encoder=model_type,
            encoder_checkpoint=None,  # FIXME: add encoder checkpoint
            out_channels=out_channels,
            final_activation="Sigmoid",
            use_strip_pooling=False,
            use_skip_connection=False,
        )

    return model


def _get_dino_checkpoints(model_type: str):
    """Downloads the model checkpoint and returns filepath to it.

    NOTE: I do this because the weights are not open and need some
    download after form submissions, etc.
    I'll host it for us locally on owncloud for simplicity.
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


def get_dinov3_model(model_type, out_channels, ndim: int = 2) -> torch.nn.Module:
    if ndim == 2:
        dino_checkpoint = _get_dino_checkpoints(model_type)
        model = UNETR(
            backbone="dinov3",
            encoder=model_type,
            encoder_checkpoint=dino_checkpoint,
            out_channels=out_channels,
            use_dino_stats=True,
            final_activation="Sigmoid",
            use_skip_connection=False,
        )
    elif ndim == 3:
        model = UNETR3D(
            backbone="dinov3",
            encoder=model_type,
            encoder_checkpoint=None,  # FIXME: add encoder checkpoint
            out_channels=out_channels,
            final_activation="Sigmoid",
            use_dino_stats=True,
            use_strip_pooling=False,
            use_skip_connection=False,
        )

    return model


def get_2d_UNETR(backbone: Literal["sam", "sam2", "dinov3"] = "sam") -> torch.nn.Module:

    if backbone == "sam":
        model = get_sam_model(ndim=2)
    elif backbone == "sam2":
        model = get_sam2_model(ndim=2)
    elif backbone == "dinov3":
        model = get_dinov3_model(ndim=2)
    else:
        raise NotImplementedError(f"Backbone {backbone} not implemented.")

    return model


def get_3d_UNETR(backbone: Literal["sam", "sam2", "dinov3"] = "sam") -> torch.nn.Module:

    if backbone == "sam":
        model = get_sam_model(ndim=3)
    elif backbone == "sam2":
        model = get_sam2_model(ndim=3)
    elif backbone == "dinov3":
        model = get_dinov3_model(ndim=3)
    else:
        raise NotImplementedError(f"Backbone {backbone} not implemented.")

    return model