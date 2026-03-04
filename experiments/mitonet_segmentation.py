import z5py
import numpy as np
from glob import glob
import configargparse
import os
import yaml
from skimage.transform import rescale, resize
from empanada_napari.inference import Engine3d
import h5py


def get_empanada_config():
    yaml_str = """
        class_names:
        1: mito

        labels:
        - 1

        thing_list:
        - 1

        model: https://zenodo.org/record/6861565/files/MitoNet_v1.pth?download=1
        model_quantized: https://zenodo.org/record/6861565/files/MitoNet_v1_quantized.pth?download=1

        padding_factor: 16
        norms:
            mean: 0.57571
            std: 0.12765

        description: >
            MitoNet_v1 was trained on the large CEM-MitoLab dataset and is a generalist
            for mitochondrial segmentation. The underlying architecture is PanopticDeeplab.
            This model is fairly large but powerful. If GPU memory is a limitation, try
            using MitoNet_v1_mini instead. Read the preprint: https://www.biorxiv.org/content/10.1101/2022.03.17.484806

        FINETUNE:
            criterion: PanopticLoss
            criterion_params:
                ce_weight: 1
                l1_weight: 0.01
                mse_weight: 200
                pr_weight: 1
                top_k_percent: 0.2
            dataset_class: SingleClassInstanceDataset
            dataset_params:
                weight_gamma: 0.7
            engine: PanopticDeepLabEngine
            engine_params:
                confidence_thr: 0.5
                label_divisor: 1000
                nms_kernel: 7
                nms_threshold: 0.1
                stuff_area: 64
                thing_list:
                - 1
                void_label: 0
        """
    return yaml.safe_load(yaml_str)


def adjust_size(input_volume, scale=None, is_segmentation=False, orig_shape=None):
    """
    ggf. meine Daten auf voxel size von MitoNet anpassen (10x10x10 sagt Chatty)
    Rescale or resize a 2D/3D volume, using interpolation appropriate for images vs. label maps.

    This function has two modes:

    1) Rescaling (when ``orig_shape is None``):
       - Uses ``skimage.transform.rescale`` with the provided ``scale``.

    2) Resizing to a target shape (when ``orig_shape is not None``):
       - Uses ``skimage.transform.resize`` to match ``orig_shape``.

    For segmentation/label volumes (``is_segmentation=True``), nearest-neighbor interpolation
    is used (``order=0`` and ``anti_aliasing=False``) to avoid creating non-integer labels.
    For intensity images (``is_segmentation=False``), default interpolation is used.

    Parameters
    ----------
    input_volume : np.ndarray
        Input image/volume (2D or 3D). The output is cast back to ``input_volume.dtype``.
    scale : float or sequence of float, optional
        Scale factor(s) passed to ``rescale``. Required when ``orig_shape`` is None.
        Examples: ``0.5`` to downsample by 2, or ``(1, 0.5, 0.5)`` for anisotropic scaling.
    is_segmentation : bool, default=False
        If True, treat ``input_volume`` as a label map and use nearest-neighbor interpolation.
    orig_shape : tuple of int, optional
        Target output shape passed to ``resize``. If provided, ``scale`` is ignored.

    Returns
    -------
    np.ndarray
        Rescaled/resized volume with the same dtype as the input.

    Notes
    -----
    - ``preserve_range=True`` is used to avoid normalization to [0, 1] by scikit-image.
    - For segmentation resizing, nearest-neighbor interpolation preserves label identities.
    """
    if orig_shape is None:
        if is_segmentation:
            input_volume = rescale(
                input_volume, scale, preserve_range=True, order=0, anti_aliasing=False,
            ).astype(input_volume.dtype)
        else:
            input_volume = rescale(input_volume, scale, preserve_range=True).astype(input_volume.dtype)
    else:
        if is_segmentation:
            input_volume = resize(
                input_volume, orig_shape, preserve_range=True, order=0, anti_aliasing=False
            ).astype(input_volume.dtype)
        else:
            input_volume = resize(input_volume, orig_shape, preserve_range=True).astype(input_volume.dtype)
    return input_volume


def segment_mitochondria(raw, visualize=False, scale=1, z_slice=None, args=None) -> dict:

    if args.scaler is not None:
        original_shape = raw.shape
        raw = adjust_size(raw, args.scaler, is_segmentation=False)

    volume = raw.astype(np.uint8)

    config = get_empanada_config()
    engine = Engine3d(model_config=config, save_panoptic=True, inference_scale=args.downsample)
    stack, trackers = engine.infer_on_axis(volume=volume, axis_name="xy")  # {'xy': 0, 'xz': 1, 'yz': 2}

    if args.scaler is not None:
        stack = adjust_size(stack, args.scaler, is_segmentation=False, orig_shape=original_shape)

    seg = stack.astype(np.uint8)

    return seg


def main(args):
    test_paths = glob(os.path.join(args.sup_input_dir, "test", "*.n5"))
    test_paths.extend(glob(os.path.join(args.sup_input_dir, "test", "*.h5")))

    for path in test_paths:
        print("Processing:", path)
        ds_name = os.path.basename(path).split(".")[0]
        ext = os.path.splitext(path)[1].lower()
        print(f"ext: {ext}")

        if ext in [".h5", ".hdf5"]:
            f = h5py.File(path, "r")
        elif ext in [".n5", ".zarr"]:
            f = z5py.File(path, "r")
        else:
            raise ValueError(f"Unsupported file extension: {ext}")

        raw = f[args.raw_key][:]

        seg = segment_mitochondria(raw, args=args)

        # store prediction/segmentation for later
        export_path = f"{args.output_dir}/evaluation/predictions/{args.model_name}"
        os.makedirs(export_path, exist_ok=True)
        with h5py.File(f"{args.output_dir}/evaluation/predictions/{args.model_name}/{ds_name}.h5", 'w') as f_out:
            f_out.create_dataset("seg", data=seg, compression='gzip')


if __name__ == "__main__":
    parser = configargparse.ArgumentParser()
    parser.add_argument("-c", "--config", is_config_file=True, help="config file path")

    parser.add_argument("--model_name", type=str, help="Name of the trained model")
    parser.add_argument("--sup_input_dir", type=str, default=None, help="Path to supervised input data directory")
    parser.add_argument("--raw_key", type=str, help="Dataset key for raw data")
    parser.add_argument("--label_key", type=str, help="Dataset key for labels")
    parser.add_argument("--output_dir", type=str, help="Directory where outputs will be saved")

    parser.add_argument("--scale", "-s", type=int, default=1, help="Downsample data while reading")
    parser.add_argument("--scaler", "-sr", type=int, default=None, help="Use empanada scaler during inference")
    parser.add_argument("--tile_size", "-t", type=int, default=0)
    parser.add_argument("--downsample", "-d", type=int, default=1)

    args = parser.parse_args()
    main(args)
