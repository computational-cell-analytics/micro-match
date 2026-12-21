import torch

from micro_match.util import get_unetr_model


def main():
    for ndim, shape in ((2, (1, 1, 128, 128)), (3, (1, 1, 2, 128, 128))):
        model = get_unetr_model(ndim, backbone="sam2", model_type="hvit_t", out_channels=2, decoder="hiera_u")
        with torch.no_grad():
            out = model(torch.rand(shape))
        assert out.shape == (1, 2, *shape[2:]), out.shape
        print(f"ndim={ndim}: output shape {tuple(out.shape)}")


if __name__ == "__main__":
    main()
