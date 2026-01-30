import z5py
import napari
import torch_em
from torch_em.model import UNet2d
import torch
def get_unet_model(
    out_channels,
    initial_features=32,
    final_activation="Sigmoid",
):

    model = UNet2d(
        in_channels=1,
        out_channels=out_channels,
        initial_features=initial_features,
        final_activation=final_activation,
    )
    return model


def load_model(checkpoint_path):
    """
    Load a pre-trained model from a checkpoint file.
    """
    model = get_unet_model(out_channels=3)

    model = torch_em.util.load_model(checkpoint=checkpoint_path, model=model)
    return model


if __name__ == "__main__":
    checkpoint_path = "/mnt/lustre-grete/usr/u19382/micro_match/trainings/2d_experiments/checkpoints/unet-2d-from-scratch/best.pt"

    model = load_model(checkpoint_path)
    print(model)

    # load data block patch
    f = z5py.File("/mnt/lustre-grete/usr/u19382/micro_match/seymour_data/supervised/test/data_block_15.n5", 'r')
    raw = f["raw"][8, :256, :256]
    print("patch_shape:", raw.shape)

    pred = model(raw)

    print("pred shape:", pred.shape)

    v = napari.Viewer()
    v.add_image(raw, name="raw")
    v.add_image(pred, name="pred")
    napari.run()
