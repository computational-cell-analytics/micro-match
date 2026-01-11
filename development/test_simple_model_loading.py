from functools import partial

import torch

from torch_em.model.unetr import UNETR2D, UNETR3D

import micro_sam
import micro_sam2

from micro_match.get_models import _get_dinov3_checkpoint


def _get_checkpoint(backbone, model_type):

    if backbone == "sam":  # TODO: decoder weights not managed atm.
        checkpoint_path, _, _ = micro_sam.util._download_sam_model(model_type)
    elif backbone == "sam2":
        checkpoint_path = micro_sam2.util._get_checkpoint(model_type)
    elif backbone == "dinov3":
        checkpoint_path = _get_dinov3_checkpoint(model_type)
    else:
        raise NotImplementedError

    return checkpoint_path


def _get_embed_dim(backbone):
    embed_dim = None

    if backbone == "sam2":
        embed_dim = 256
    elif backbone in ["sam", "dinov3"]:
        embed_dim = 768

    return embed_dim


def test_unetr(ndim, backbone, model_type):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load dummy data
    if ndim == 2:
        image = torch.ones((1, 1, 512, 512)).to(device)
    elif ndim == 3:
        image = torch.ones((1, 1, 4, 512, 512)).to(device)
    else:
        raise ValueError("ndim is not as expected.")

    # Get the model class.
    if ndim == 2:
        model_class = UNETR2D
    else:
        model_class = partial(UNETR3D, use_strip_pooling=False)

    # Load the model
    model = model_class(
        img_size=1024,
        backbone=backbone,
        encoder=model_type,
        encoder_checkpoint=_get_checkpoint(backbone=backbone, model_type=model_type),
        out_channels=1,
        resize_input=True,
        final_activation="Sigmoid",
        use_skip_connection=False,
        use_conv_transpose=False,
        use_sam_stats="sam" in backbone,
        use_dino_stats="dino" in backbone,
        embed_dim=_get_embed_dim(backbone=backbone),
    )
    model.to(device)

    # Make a dummy forward pass
    out = model(image)
    print("Here's how the outputs look:", out.shape)

    # Und das was.
    print(f"It's a success with '{backbone}' and '{model_type}' combination.")
    print()


def main():
    # Test SAM models
    # NOTE: All works here.
    test_unetr(2, "sam", "vit_b")
    test_unetr(3, "sam", "vit_b")

    # Test SAM2 models
    # NOTE: All works here.
    test_unetr(2, "sam2", "hvit_b")
    test_unetr(3, "sam2", "hvit_b")

    # Test DINOv3 models
    # NOTE: All works here.
    test_unetr(2, "dinov3", "vit_b")
    test_unetr(3, "dinov3", "vit_b")


if __name__ == "__main__":
    main()
