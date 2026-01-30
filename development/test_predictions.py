import z5py
import torch_em
from torch_em.model import UNet2d
import torch
from torch_em.util.prediction import predict_with_halo
import numpy as np
from torch_em.transform.raw import standardize


def preprocess_2d(inp):
    inp = standardize(inp)
    inp = np.squeeze(inp, axis=0)
    return inp


def postprocess_2d(inp):
    inp = np.expand_dims(inp, axis=1)
    return inp


def predict(data, model, patch_shape):
    """
    Run a prediction using a trained model on the given data.
    """

    gpu_ids = ["cuda"] if torch.cuda.is_available() else ["cpu"]
    halo = [0, 32, 32]

    block_shape = [p - 2*h for p, h in zip(patch_shape, halo)]

    pred = predict_with_halo(
        data,
        model,
        gpu_ids=gpu_ids,
        block_shape=block_shape,
        halo=halo,
        preprocess=preprocess_2d,
        postprocess=postprocess_2d
    )
    return pred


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
    model = get_unet_model(out_channels=3)
    model = torch_em.util.load_model(checkpoint=checkpoint_path, model=model) #, device='cpu')
    return model


if __name__ == "__main__":
    checkpoint_path = "/mnt/lustre-grete/usr/u19382/micro_match/trainings/2d_experiments/checkpoints/unet-2d-from-scratch/best.pt"

    model = load_model(checkpoint_path)

    # load data block patch
    f = z5py.File("/mnt/lustre-grete/usr/u19382/micro_match/seymour_data/supervised/test/data_block_15.n5", 'r')
    raw = f["raw"][0:4, :, :]
    print("raw shape:", raw.shape)

    pred = predict(raw, model, patch_shape=[1, 256, 256])

    print("pred shape:", pred.shape)
