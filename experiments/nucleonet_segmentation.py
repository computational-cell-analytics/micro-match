"""Zero-shot 3D nucleus segmentation with NucleoNet (empanada) on the test split of a seymour domain adaptation target.

Runs empanada's 3D stack inference along xy (the napari plugin's volume inference with 'Run ortho-plane' disabled):
2D panoptic segmentation per z-slice, instances tracked through the stack, small (< min_size voxels) and flat
(< min_extent) objects removed. The result is stored at <output_dir>/evaluation/predictions/<model_name>/<ds_name>.h5,
which is where nucleonet_evaluation.py reads it from.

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


def get_empanada_config():
    # Copy of empanada_napari/configs/NucleoNet_base_v2.yaml (empanada-napari 1.2.4).
    yaml_str = """
        class_names:
            1: nuclei

        labels:
        - 1

        thing_list:
        - 1

        model: https://zenodo.org/records/18142651/files/PanopticDeepLabPR_5f023685-7433-404c-9f3d-692898aff9ab_panoptic_deeplab_pointrend.pth?download=1
        model_quantized: https://zenodo.org/records/18142651/files/PanopticDeepLabPR_5f023685-7433-404c-9f3d-692898aff9ab_panoptic_deeplab_pointrend_quantized.pth?download=1

        padding_factor: 512
        norms:
            mean: 0.57571
            std: 0.12765

        description: >
            NucleoNet was trained on a massive heterogeneous dataset of >30,000 images and is a generalist for nuclear
            segmentation in EM. The underlying architecture is Panoptic DeepLab, capable of robust instance segmentation
            in 2D and 3D across diverse modalities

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


def get_engine(args):
    # Defaults of the empanada napari 3D inference widget.
    return Engine3d(
        model_config=get_empanada_config(),
        inference_scale=args.downsample,
        median_kernel_size=3,
        nms_kernel=3,
        nms_threshold=0.1,
        confidence_thr=0.5,
        min_size=500,
        min_extent=5,
        label_divisor=10000,
        save_panoptic=True,
    )


def segment_nuclei(raw, engine) -> np.ndarray:
    volume = raw.astype(np.uint8)
    # stack holds the tracked 3D instances as panoptic labels (class_id * label_divisor + instance_id)
    stack, trackers = engine.infer_on_axis(volume=volume, axis_name="xy")  # {'xy': 0, 'xz': 1, 'yz': 2}
    seg, _, _ = relabel_sequential(stack)
    return seg.astype(np.uint32)


def main(args):
    test_paths = get_paths(args.sup_input_dir, "test")
    export_path = f"{args.output_dir}/evaluation/predictions/{args.model_name}"
    os.makedirs(export_path, exist_ok=True)

    engine = get_engine(args)

    for path in test_paths:
        ds_name = os.path.basename(path).split(".")[0]
        output_path = f"{export_path}/{ds_name}.h5"
        if os.path.exists(output_path):
            print("Segmentation exists already, skipping:", output_path)
            continue

        print("Processing:", path)
        with h5py.File(path, "r") as f:
            raw = f[args.raw_key][:]

        seg = segment_nuclei(raw, engine)
        print(f"Found {int(seg.max())} nuclei in {ds_name}")

        # store prediction/segmentation for later
        with h5py.File(output_path, "w") as f_out:
            f_out.create_dataset("seg", data=seg, compression="gzip")


if __name__ == "__main__":
    parser = configargparse.ArgumentParser()
    parser.add_argument("-c", "--config", is_config_file=True, help="config file path")

    parser.add_argument("--model_name", type=str, help="Name of the model, used for the prediction folder")
    parser.add_argument("--sup_input_dir", type=str, default=None, help="Path to supervised input data directory")
    parser.add_argument("--raw_key", type=str, help="Dataset key for raw data")
    parser.add_argument("--label_key", type=str, help="Dataset key for labels")
    parser.add_argument("--output_dir", type=str, help="Directory where outputs will be saved")

    parser.add_argument("--downsample", "-d", type=int, default=1, help="empanada inference scale (downsampling)")

    args = parser.parse_args()
    main(args)
