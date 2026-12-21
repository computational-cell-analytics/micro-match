import os
import shutil
import sys

import configargparse
import h5py
import numpy as np
from scipy.ndimage import center_of_mass, find_objects
from skimage.segmentation import watershed
from torch_em.util.segmentation import size_filter

from micro_match.util import open_file, get_paths

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evaluate_3d_model import (
    evaluate_block,
    export_average_results,
    export_results,
    load_model,
    predict,
)


# Seeded watershed parameters. These are tuned for the igor data and are not exposed as CLI arguments.
FOREGROUND_THRESHOLD = 0.5   # threshold on the foreground channel, gives the watershed mask
MIN_SIZE = 2000              # minimum instance size, a property of the data rather than of the model
# Half axes (z, xy) of the seed ellipsoid around each nucleus center, clipped to the nucleus.
# (0, 0) is the bare center voxel; the msa on the test block grows monotonically with the radius,
# (0,0) / (2,32) / (4,64) / (8,128) gave 0.06 / 0.15 / 0.16 / 0.20 for the micro-sam em model.
SEED_RADIUS = (8, 128)
SEG_KEY = "seg_nuclei"        # the cached prediction files already hold the multicut "seg"
RESULT_SUBDIR = "nuclei_ws"   # keeps the result csvs apart from the multicut ones


def nucleus_seeds(nuclei, mask):
    """Paint one seed per nucleus, centered on the nucleus center point.

    A single center voxel would have to flood out through the nuclear envelope of the boundary
    map, which chokes the watershed, so the seed is grown to an ellipsoid with the half axes
    SEED_RADIUS and clipped to the nucleus.
    """

    nucleus_ids = np.unique(nuclei)
    nucleus_ids = nucleus_ids[nucleus_ids != 0]
    centers = center_of_mass(nuclei > 0, nuclei, nucleus_ids)
    boxes = find_objects(nuclei.astype("int64"))

    seeds = np.zeros(nuclei.shape, dtype="uint32")
    n_moved, dropped = 0, []
    radius = (SEED_RADIUS[0], SEED_RADIUS[1], SEED_RADIUS[1])

    for seed_id, (nucleus_id, center) in enumerate(zip(nucleus_ids, centers), start=1):
        # the seed is clipped to the nucleus, so everything happens within its bounding box
        box = boxes[int(nucleus_id) - 1]
        offset = np.array([sl.start for sl in box])
        inside = nuclei[box] == nucleus_id

        point = np.round(center).astype("int64")
        if not (inside[tuple(point - offset)] and mask[tuple(point)]):
            # the center of a concave or block border nucleus can lie outside of it, and a seed
            # outside of the mask is lost by the watershed together with its cell
            candidates = np.argwhere(inside & mask[box])
            if len(candidates) == 0:
                candidates = np.argwhere(inside)
            if len(candidates) == 0:
                dropped.append(int(nucleus_id))
                continue
            candidates = candidates + offset
            point = candidates[np.argmin(((candidates - center) ** 2).sum(axis=1))]
            n_moved += 1

        grid = np.ogrid[tuple(slice(0, sl.stop - sl.start) for sl in box)]
        ball = sum(((co - ce) / max(rh, 1e-9)) ** 2
                   for co, ce, rh in zip(grid, point - offset, radius)) <= 1
        region = seeds[box]
        region[ball & inside] = seed_id

    return seeds, nucleus_ids, n_moved, dropped


def segment_with_seeded_watershed(pred, nuclei):
    """Segment cells by a watershed over the boundary map, seeded from the nuclei."""

    foreground, boundaries = pred

    # the mask is a keep mask: the watershed never floods outside of it
    mask = foreground > FOREGROUND_THRESHOLD

    seeds, nucleus_ids, n_moved, dropped = nucleus_seeds(nuclei, mask)
    print(f"  {len(nucleus_ids)} nuclei, {n_moved} seeds moved into the nucleus / foreground"
          + (f", {len(dropped)} dropped: {dropped}" if dropped else ""))

    seg = watershed(boundaries, markers=seeds, mask=mask)

    return seg.astype("uint32")


def predict_and_cache(paths, pred_dir, args):
    """Run inference on all paths and cache predictions; skip if already on disk.

    Returns whether anything was computed. The cache is shared with evaluate_igor_model.py,
    so it must only be cleaned up by the run that filled it.
    """
    os.makedirs(pred_dir, exist_ok=True)
    model = None
    for path in paths:
        ds_name = os.path.basename(path).split(".")[0]
        pred_path = os.path.join(pred_dir, f"{ds_name}.h5")
        if os.path.exists(pred_path):
            print(f"Prediction already cached for {ds_name}, skipping.")
            continue
        print(f"Predict and save prediction for {ds_name}")
        if model is None:  # the model is only needed for a prediction that is not cached yet
            model = load_model(args)
        with open_file(path) as f:
            raw = f[args.raw_key][:].astype(np.float32)
        pred = predict(raw, model, args)
        with h5py.File(pred_path, 'w') as f:
            f.create_dataset("pred", data=pred, compression='gzip')
    return model is not None


def evaluate_model(args):
    pred_dir = os.path.join(args.output_dir, "evaluation", "predictions", args.model_name, "test")
    test_paths = get_paths(args.sup_input_dir, "test")

    print(f"Seed radius (z, xy): {SEED_RADIUS}")
    print(f"Foreground threshold: {FOREGROUND_THRESHOLD}")
    print(f"Minimum instance size: {MIN_SIZE}")

    computed = predict_and_cache(test_paths, pred_dir, args)

    all_scores = []
    for path in test_paths:
        ds_name = os.path.basename(path).split(".")[0]
        pred_path = os.path.join(pred_dir, f"{ds_name}.h5")

        with open_file(path) as f:
            labels = f[args.label_key][:]
            if args.nuclei_key not in f:
                raise RuntimeError(
                    f"{path} has no '{args.nuclei_key}'. Run add_nuclei_to_blocks.py of the igor "
                    "repository to add the nuclei to the data blocks."
                )
            nuclei = f[args.nuclei_key][:]
        with open_file(pred_path) as f:
            pred = f["pred"][:]

        # only cells that contain a nucleus can be found by a nucleus seeded watershed
        print(f"Segment {ds_name} ({len(np.unique(labels)) - 1} annotated cells):")
        seg = size_filter(segment_with_seeded_watershed(pred, nuclei), MIN_SIZE)
        with h5py.File(pred_path, 'a') as f:
            if SEG_KEY in f:
                del f[SEG_KEY]
            f.create_dataset(SEG_KEY, data=seg, compression='gzip')

        if args.no_export:
            continue
        metrics_dict = evaluate_block(seg, labels)
        print(f"Evaluation scores for {ds_name}:", metrics_dict)
        all_scores.append(metrics_dict)
        # the model name stays the same, only the csv lands in its own subdirectory
        export_results(metrics_dict, ds_name, args, subdir=RESULT_SUBDIR)

    if all_scores and not args.no_export:
        export_average_results(all_scores, args, subdir=RESULT_SUBDIR)

    if computed and not args.store_pred:
        shutil.rmtree(pred_dir)


if __name__ == "__main__":
    parser = configargparse.ArgumentParser()
    parser.add_argument("-c", "--config", is_config_file=True, help="config file path")

    parser.add_argument("--model_name", type=str, help="Name of the trained model")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to source model checkpoint")
    parser.add_argument("--unsup_input_dir", type=str, help="Path to unsupervised input data directory")
    parser.add_argument("--sup_input_dir", type=str, help="Path to supervised input data directory")
    parser.add_argument("--raw_key", type=str, help="Dataset key for raw data")
    parser.add_argument("--label_key", type=str, help="Dataset key for labels")
    parser.add_argument("--nuclei_key", type=str, default="labels/nuclei",
                        help="Dataset key for the nuclei used as watershed seeds")
    parser.add_argument("--output_dir", type=str, help="Directory where outputs will be saved")

    parser.add_argument("--sup_warm_up_iterations", type=int, default=0, help="Supervised training warm-up iterations")
    parser.add_argument("--ndim", type=int, help="Number of dimensions (2 or 3)")
    parser.add_argument("--backbone", type=str, default=None, help="UNETR backbone")
    parser.add_argument("--model_type", type=str, default=None, help="Model type (vit_t, vit_b, ...)")
    parser.add_argument(
        "--init_decoder", action="store_true", default=False, help="Load microsam decoder weights"
    )
    parser.add_argument(
        "--decoder", type=str, default="unetr", choices=["unetr", "hiera_u"],
        help="Decoder of the UNETR: 'unetr' or 'hiera_u' (HybridUNETR, needs the sam2 backbone)"
    )
    parser.add_argument("--out_channels", type=int, default=2, help="Number of output channels")
    parser.add_argument(
        "--boundary_transform", action="store_true", default=False, help="Add boundary transform to labels"
    )
    parser.add_argument(
        "--distance_transform", action="store_true", default=False, help="Add distance transform to labels"
    )
    parser.add_argument(
        "--affinity_transform", action="store_true", default=False, help="Add affinity transform to labels"
    )
    parser.add_argument("--patch_shape", type=int, nargs=3, help="Patch shape as three integers")
    parser.add_argument("--batch_size", type=int, help="Training batch size")
    parser.add_argument("--n_iterations", type=int, help="Number of iterations")
    parser.add_argument("--n_samples_train", type=int, default=None, help="Number of training samples")
    parser.add_argument("--n_samples_val", type=int, default=None, help="Number of validation samples")
    parser.add_argument("--learning_rate", type=float, default=1e-4, help="Learning rate")
    parser.add_argument(
        "--confidence_threshold", type=float, default=0.9, help="(Start) Confidence threshold for pseudo labeling"
    )
    parser.add_argument(
        "--ct_scheduler", action="store_true", default=False, help="Confidence threshold scheduler"
    )
    parser.add_argument(
        "--ct_increase", action="store_true", default=False, help="Increase confidence threshold instead of decreasing"
    )
    parser.add_argument("--ct_last_step", type=int, default=None, help="Last iteration for ct scheduler")
    parser.add_argument("--ct_patience", type=int, default=5, help="Patience before updating confidence threshold")
    parser.add_argument("--min_ct", type=float, default=0.5, help="Minimum confidence threshold")
    parser.add_argument("--max_ct", type=float, default=0.9, help="Maximum confidence threshold")
    parser.add_argument("--ct_step", type=float, default=0.05, help="Confidence threshold step")
    parser.add_argument(
        "--ct_warm_up_iterations", type=int, default=0, help="Number of warm-up epochs for ct scheduler"
    )
    parser.add_argument(
        "--complementary_dropout", action="store_true", default=False, help="Complementary feature dropout"
    )

    parser.add_argument(
        "--store_pred", action="store_true", default=False, help="Store prediction and segmentation results"
    )

    parser.add_argument(
        "--no_export", action="store_true", default=False, help="Don't export to csv"
    )

    args = parser.parse_args()

    print(f"Compute prediction and evaluation metrics on the test data for model: {args.model_name}")

    evaluate_model(args)
