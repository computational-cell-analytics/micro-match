import numpy as np
import napari
import os
from skimage.segmentation import find_boundaries
from micro_match.util import open_file


def _to_uint8_for_png(arr, is_label=False):
    arr = np.asarray(arr)

    if arr.dtype == np.bool_:
        return arr.astype(np.uint8) * 255

    if is_label:
        arr = arr.astype(np.float32)
        max_val = arr.max()
        if max_val <= 0:
            return np.zeros(arr.shape, dtype=np.uint8)
        return (255.0 * (arr / max_val)).astype(np.uint8)

    arr = arr.astype(np.float32)
    vmin, vmax = np.percentile(arr, (1, 99))
    if vmax <= vmin:
        vmin, vmax = arr.min(), arr.max()
    if vmax <= vmin:
        return np.zeros(arr.shape, dtype=np.uint8)

    arr = np.clip((arr - vmin) / (vmax - vmin), 0.0, 1.0)
    return (255.0 * arr).astype(np.uint8)


def _labels_to_rgb(seg2d, seed=42):
    seg2d = np.asarray(seg2d)
    if seg2d.ndim != 2:
        raise ValueError(f"Expected 2D label image, got shape {seg2d.shape}")

    seg_ids = seg2d.astype(np.int64)
    max_id = int(seg_ids.max()) if seg_ids.size else 0
    if max_id < 0:
        raise ValueError("Label IDs must be non-negative for color mapping.")

    rng = np.random.default_rng(seed)
    lut = rng.integers(0, 256, size=(max_id + 1, 3), dtype=np.uint8)
    lut[0] = 0  # background stays black
    return lut[seg_ids]


def _find_boundaries(labels_2d):
    """Detect boundaries in a 2D label image using skimage and return as yellow RGBA with transparent background."""
    labels_2d = np.asarray(labels_2d, dtype=np.int32)
    boundaries = find_boundaries(labels_2d, mode='thick')

    # Create RGBA image with yellow boundaries (255, 255, 0, 255) on transparent background (0, 0, 0, 0)
    rgba_boundaries = np.zeros((*boundaries.shape, 4), dtype=np.uint8)
    rgba_boundaries[boundaries, 0] = 255  # Red channel
    rgba_boundaries[boundaries, 1] = 255  # Green channel
    rgba_boundaries[boundaries, 2] = 0    # Blue channel
    rgba_boundaries[boundaries, 3] = 255  # Alpha channel (opaque for boundaries)
    # Background stays at (0, 0, 0, 0) which is transparent

    return rgba_boundaries


def view_more_models(file_name, dataset, models, z_slice=None, output_path=None, visualize=True):

    input_path = "/Users/marei/git-repositories/micro-match/experiments"

    ext = "n5" if dataset == "mito_em" else "h5"
    raw_path = f"/Users/marei/fruit-fly-data/micro-match/data/{dataset}/test/{file_name}.{ext}"
    crop = np.s_[:64, :512, :512] if dataset == "mito_em" else np.s_[:]
    label_key = {"cremi": "labels/neurons", "seymour": "labels/nuclei"}.get(dataset, "labels")

    has_raw = os.path.exists(raw_path)
    if has_raw:
        with open_file(raw_path) as f:
            raw = f['raw'][crop]
            labels = f[label_key][crop]
    else:
        print(f"No raw data found at {raw_path}, showing predictions only.")
    if has_raw and z_slice is not None:  # save as .png
        napari.utils.io.imsave(
            f"{output_path}/raw_{file_name}_z{z_slice}.png",
            _to_uint8_for_png(raw[z_slice]),
        )
        napari.utils.io.imsave(
            f"{output_path}/labels_{file_name}_z{z_slice}.png",
            _to_uint8_for_png(labels[z_slice], is_label=True),
        )

        # Also save label boundaries
        label_boundaries = _find_boundaries(labels[z_slice])
        napari.utils.io.imsave(f"{output_path}/labels_boundaries_{file_name}_z{z_slice}.png", label_boundaries)

    if visualize:
        v = napari.Viewer()
        if has_raw:
            v.add_image(raw, name='raw')
            v.add_labels(labels, name='labels')

    pred_dir = f"{input_path}/{dataset}/model_benchmarking/evaluation/predictions"
    # mito_em predictions are stored already cropped and contain only "seg"
    if dataset == "mito_em":
        pred_dir += "/cropped"
    for model in models:

        # cremi predictions are stored in an extra "test" subfolder
        sub = "test/" if dataset == "cremi" else ""
        f_pred = open_file(f"{pred_dir}/{model}/{sub}{file_name}.h5")
        pred = f_pred['pred'][:] if 'pred' in f_pred else None
        seg = f_pred['seg'][:]

        if z_slice is not None:  # save as .png
            if pred is None:
                pass
            elif dataset == "cremi":
                pred_z_slice = pred[0, z_slice, :, :]
                pred_y_slice = pred[1, z_slice, :, :]
                pred_x_slice = pred[2, z_slice, :, :]
                napari.utils.io.imsave(
                    f"{output_path}/{model}_{file_name}_z{z_slice}_predz.png",
                    _to_uint8_for_png(pred_z_slice),
                )
                napari.utils.io.imsave(
                    f"{output_path}/{model}_{file_name}_z{z_slice}_predy.png",
                    _to_uint8_for_png(pred_y_slice),
                )
                napari.utils.io.imsave(
                    f"{output_path}/{model}_{file_name}_z{z_slice}_predx.png",
                    _to_uint8_for_png(pred_x_slice),
                )
            else:
                pred_1_slice = pred[0, z_slice, :, :]
                pred_2_slice = pred[1, z_slice, :, :]
                napari.utils.io.imsave(
                    f"{output_path}/{model}_{file_name}_z{z_slice}_pred1.png",
                    _to_uint8_for_png(pred_1_slice),
                )
                napari.utils.io.imsave(
                    f"{output_path}/{model}_{file_name}_z{z_slice}_pred2.png",
                    _to_uint8_for_png(pred_2_slice),
                )
            seg_slice = seg[z_slice]
            napari.utils.io.imsave(f"{output_path}/{model}_{file_name}_z{z_slice}_seg.png", _labels_to_rgb(seg_slice))
        if visualize:
            if has_raw:
                v.add_image(raw, name=f"raw_{model}")
            v.add_labels(seg, name=model)

    if visualize:
        # one grid tile per model; with raw, each tile overlays the segmentation on its own raw copy
        v.grid.enabled = True
        v.grid.stride = 2 if has_raw else 1
        napari.run()


if __name__ == "__main__":
    # dataset = "seymour"
    # models = ["unet-from-scratch", "sam", "uni-matchv2-sam"]
    # file_name = "data_block_27"  # test blocks: 15, 19, 20, 27
    dataset = "mito_em"
    models = ["unet-from-scratch", "sam2", "fix-match-sam2"]
    file_name = "human_test"  # test volumes: human_test, rat_test
    # dataset = "cremi"
    # models = ["unet-from-scratch", "microsam-em", "uni-matchv2-microsam-em"]
    # file_name = "cremi_C_27_test" # z-slice 12 / 53 # test volumes: cremi_{A,B,C}_27_test
    z_slice = None
    visualize = True
    output_path = f"/Users/marei/git-repositories/micro-match/experiments/plotting/predictions/{dataset}"
    if not os.path.exists(output_path):
        os.makedirs(output_path)
    view_more_models(
        file_name=file_name,
        dataset=dataset,
        models=models,
        z_slice=z_slice,
        output_path=output_path,
        visualize=visualize,
    )
