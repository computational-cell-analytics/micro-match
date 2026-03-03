import z5py
import h5py
import numpy as np
import napari
from glob import glob
import os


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


def view_more_models(dataset, models, z_slice=None, output_path=None, visualize=True):
    # file_name = "cremi_A_27_test"
    file_name = "data_block_20"

    if dataset == "cremi":
        raw_path = f"/Users/marei/git-repositories/micro-match/experiments/{dataset}/model_benchmarking/evaluation/predictions/test/{file_name}.n5"
        with z5py.File(raw_path, 'r') as f:
            raw = f['raw'][:]
            labels = f['labels/neurons'][:]
    else:
        raw_path = f"/Users/marei/git-repositories/micro-match/experiments/{dataset}/model_benchmarking/evaluation/predictions/{models[0]}/{file_name}.h5"
        with h5py.File(raw_path, 'r') as f:
            raw = f['raw'][:]
            labels = f['labels'][:]
    
    
    # For mito_em dataset, only use the first 64 z-slices and 512x512 spatial crop
    if dataset == "mito_em":
        raw = raw[:64, :512, :512]
        labels = labels[:64, :512, :512]
    if z_slice is not None: # save as .png
        if not (0 <= z_slice < raw.shape[0]):
            raise ValueError(f"z_slice={z_slice} is out of bounds for volume depth {raw.shape[0]}")

        napari.utils.io.imsave(f"{output_path}/raw_{file_name}_z{z_slice}.png", _to_uint8_for_png(raw[z_slice]))
        napari.utils.io.imsave(f"{output_path}/labels_{file_name}_z{z_slice}.png", _to_uint8_for_png(labels[z_slice], is_label=True))

    if visualize:
        v = napari.Viewer()
        v.add_image(raw, name='raw')
        v.add_image(labels, name='labels')

    for model in models:
        with h5py.File(f"/Users/marei/git-repositories/micro-match/experiments/{dataset}/model_benchmarking/evaluation/predictions/{model}/{file_name}.h5", 'r') as f_pred:
            pred = f_pred['pred'][:]
            seg = f_pred['seg'][:]
        
        # Apply same crop for mito_em dataset
        if dataset == "mito_em":
            seg = seg[:64, :512, :512]

        if z_slice is not None: # save as .png
            if dataset == "cremi":
                pred_z_slice = pred[0, z_slice, :, :]
                pred_y_slice = pred[1, z_slice, :, :]
                pred_x_slice = pred[2, z_slice, :, :]
                napari.utils.io.imsave(f"{output_path}/{model}_{file_name}_z{z_slice}_predz.png", _to_uint8_for_png(pred_z_slice))
                napari.utils.io.imsave(f"{output_path}/{model}_{file_name}_z{z_slice}_predy.png", _to_uint8_for_png(pred_y_slice))
                napari.utils.io.imsave(f"{output_path}/{model}_{file_name}_z{z_slice}_predx.png", _to_uint8_for_png(pred_x_slice))
            else:
                pred_1_slice = pred[0, z_slice, :, :]
                pred_2_slice = pred[1, z_slice, :, :]
                napari.utils.io.imsave(f"{output_path}/{model}_{file_name}_z{z_slice}_pred1.png", _to_uint8_for_png(pred_1_slice))
                napari.utils.io.imsave(f"{output_path}/{model}_{file_name}_z{z_slice}_pred2.png", _to_uint8_for_png(pred_2_slice))
            seg_slice = seg[z_slice]
            napari.utils.io.imsave(f"{output_path}/{model}_{file_name}_z{z_slice}_seg.png", _labels_to_rgb(seg_slice))
        if visualize:
            v.add_labels(seg, name=model)
    
    if visualize:
        napari.run()


def view_one_model():
    model_name = "unet-from scratch"
    data_paths = glob(os.path.join(
        "/Users/marei/git-repositories/micro-match/experiments/seymour/model_benchmarking/evaluation/predictions/", model_name, "*.n5"
    ))

    for path in data_paths:
        print(f"Loading data from: {path}")
        f = z5py.File(path, 'r')
        raw = f['raw'][:]
        labels = f['labels'][:]
        pred = f['pred'][:]
        seg = f['seg'][:]

        v = napari.Viewer()
        v.add_image(raw, name='raw')
        v.add_image(labels, name='labels')
        # v.add_image(pred[0], name='foreg')
        # v.add_image(pred[1], name='aff_y')
        # v.add_image(pred[2], name='aff_x')
        v.add_labels(seg, name='seg')
        napari.run()


if __name__ == "__main__":
    dataset = "seymour"
    # models = ["unet-from-scratch", "unetr-microsam-lm", "micromatch-em"]
    # dataset = "mito_em"
    # models = ["unet-from-scratch", "unetr-microsam-lm", "mean-teacher-unetr-sam"]
    # dataset = "cremi"
    # models = ["unet-from-scratch", "unetr-sam", "mean-teacher-unetr-sam"]
    models = ["micromatch-em"]

    z_slice = 30
    output_path = f"/Users/marei/git-repositories/micro-match/experiments/plotting/start_figure/{dataset}"
    if not os.path.exists(output_path):
        os.makedirs(output_path)
    view_more_models(dataset=dataset, models=models, z_slice=z_slice, output_path=output_path, visualize=False)