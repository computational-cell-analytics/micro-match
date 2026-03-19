import numpy as np
import matplotlib.pyplot as plt
import os
import torch

def pick_slice_binary(mask_3d):
    Z = mask_3d.shape[0]
    valid = [z for z in range(Z) if mask_3d[z].sum() > 0]
    if len(valid) > 0:
        return int(np.random.choice(valid))
    fg = mask_3d.sum(axis=(1, 2))
    return int(np.argmax(fg))

def pick_z_slice(vol, z):
    # supports (Z,Y,X) or (1,Z,Y,X)
    if vol.ndim == 4:
        return vol[0, z]
    return vol[z]

def plot_prediction_single_channel(
    image,
    gt,
    pred,
    z=None,
    dice_val=None,
    output_path=None,
    title="Prediction"
):
    """
    image: (Z,Y,X) or (1,Z,Y,X)
    gt: (Z,Y,X)
    pred: (Z,Y,X) or (1,Z,Y,X)
    """

    # pick slice
    if z is None:
        z = pick_slice_binary(gt)

    img_slice = pick_z_slice(image, z)
    gt_slice = pick_z_slice(gt, z)
    pred_slice = pick_z_slice(pred, z)

    # normalize image
    img_norm = img_slice.astype(np.float32)
    img_norm -= img_norm.min()
    img_norm /= (img_norm.max() + 1e-6)

    # ensure numpy
    if isinstance(pred_slice, torch.Tensor):
        pred_slice = pred_slice.cpu().numpy()
    if isinstance(gt_slice, torch.Tensor):
        gt_slice = gt_slice.cpu().numpy()

    # plotting
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    axes[0].imshow(img_norm, cmap="gray")
    axes[0].set_title(f"Image (z={z})")
    axes[0].axis("off")

    axes[1].imshow(gt_slice, cmap="gray")
    axes[1].set_title("GT")
    axes[1].axis("off")

    axes[2].imshow(pred_slice, cmap="gray", vmin=0, vmax=1)
    if dice_val is not None:
        axes[2].set_title(f"Pred\nDice={dice_val:.3f}")
    else:
        axes[2].set_title("Pred")
    axes[2].axis("off")

    plt.suptitle(title)
    plt.tight_layout()

    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches="tight")

    plt.show()
    plt.close(fig)

    return z

def _to_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return x


def _is_binary(x):
    x = np.unique(x)
    return np.all(np.isin(x, [0, 1]))


def plot_row(data_dict, output_path, z=None, title=None, figsize=(4, 4)):
    """
    data_dict: dict[str, array]
        arrays can be (Z,Y,X), (1,Z,Y,X), or (Y,X)
    z: slice index (if None, tries to infer or uses middle slice)
    """

    keys = list(data_dict.keys())
    n = len(keys)

    fig, axes = plt.subplots(1, n, figsize=(figsize[0] * n, figsize[1]))

    if n == 1:
        axes = [axes]

    for i, key in enumerate(keys):
        x = _to_numpy(data_dict[key])

        # Handle shapes
        if x.ndim == 4:       # (1,Z,Y,X)
            x = x[0]
        if x.ndim == 3:       # (Z,Y,X)
            if z is None:
                z_ = x.shape[0] // 2
            else:
                z_ = z
            x = x[z_]

        # Normalize grayscale images
        if not _is_binary(x):
            x = x.astype(np.float32)
            x -= x.min()
            x /= (x.max() + 1e-6)
            axes[i].imshow(x, cmap="gray")
        else:
            axes[i].imshow(x, cmap="gray", vmin=0, vmax=1)

        axes[i].set_title(key)
        axes[i].axis("off")

    if title is not None:
        plt.suptitle(title)

    plt.tight_layout()

    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches="tight")