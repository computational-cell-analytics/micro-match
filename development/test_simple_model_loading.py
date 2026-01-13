from functools import partial

import torch

from torch_em.model.unetr import UNETR2D, UNETR3D

import micro_sam
import micro_sam2

from micro_match.get_models import get_UNETR_model


def test_unetr(ndim, backbone, model_type):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load dummy data
    if ndim == 2:
        image = torch.ones((1, 1, 512, 512)).to(device)
    elif ndim == 3:
        image = torch.ones((1, 1, 4, 512, 512)).to(device)
    else:
        raise ValueError("ndim is not as expected.")

    model = get_UNETR_model(ndim, backbone, model_type)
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

    # Test microSAM models
    # NOTE: All works here.
    test_unetr(2, "sam", "vit_b_em_organelles")
    test_unetr(3, "sam", "vit_b_em_organelles")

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
