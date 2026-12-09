"""Zero-shot 3D mitochondria segmentation with MitoNet (empanada) on the test split of a domain adaptation target.

Runs empanada's 3D stack inference along xy. The result is stored at
<output_dir>/evaluation/predictions/<model_name>/<ds_name>.h5, which is where mitonet_evaluation.py reads it from.

Needs an environment with empanada-napari (mitonet_env); micro_match is not imported, because it requires torch_em.
"""
import os
from glob import glob

import configargparse
import h5py
import numpy as np
import yaml
from empanada_napari.inference import Engine3d
from skimage.segmentation import relabel_sequential
from skimage.transform import rescale, resize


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


def get_paths(input_dir, split):
    """Collect the .h5 blocks of the given data split (same as micro_match.util.get_paths for .h5 data)."""
    return sorted(glob(os.path.join(input_dir, split, "*.h5")))


def adjust_size(input_volume, scale=None, is_segmentation=False, orig_shape=None):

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


def segment_mitochondria(raw, args=None) -> dict:

    if args.scaler is not None:
        original_shape = raw.shape
        raw = adjust_size(raw, args.scaler, is_segmentation=False)

    volume = raw.astype(np.uint8)

    config = get_empanada_config()
    engine = Engine3d(model_config=config, save_panoptic=True, inference_scale=args.downsample)
    stack, trackers = engine.infer_on_axis(volume=volume, axis_name="xy")  # {'xy': 0, 'xz': 1, 'yz': 2}

    if args.scaler is not None:
        # nearest-neighbor resize, interpolating would mix instance ids
        stack = adjust_size(stack, args.scaler, is_segmentation=True, orig_shape=original_shape)

    # stack holds panoptic labels (class_id * label_divisor + instance_id) as uint32. Relabel to 1..N and keep a wide
    # dtype: casting to uint8 wrapped the ids modulo 256, merging instances and turning some into background.
    seg, _, _ = relabel_sequential(stack)
    return seg.astype(np.uint32)


def main(args):
    test_paths = get_paths(args.sup_input_dir, "test")
    export_path = f"{args.output_dir}/evaluation/predictions/{args.model_name}"
    os.makedirs(export_path, exist_ok=True)

    for path in test_paths:
        ds_name = os.path.basename(path).split(".")[0]
        output_path = f"{export_path}/{ds_name}.h5"
        if os.path.exists(output_path):
            print("Segmentation exists already, skipping:", output_path)
            continue

        print("Processing:", path)
        with h5py.File(path, "r") as f:
            raw = f[args.raw_key][:]

        seg = segment_mitochondria(raw, args=args)
        print(f"Found {int(seg.max())} mitochondria in {ds_name}")

        # store prediction/segmentation for later
        with h5py.File(output_path, "w") as f_out:
            f_out.create_dataset("seg", data=seg, compression="gzip")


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
