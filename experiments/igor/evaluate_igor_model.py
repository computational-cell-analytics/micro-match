import os
import configargparse
import sys
import shutil

import h5py
import numpy as np
import elf.segmentation.features as feats
import elf.segmentation.multicut as mc
import elf.segmentation.watershed as ws
from elf.evaluation import mean_segmentation_accuracy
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


# Multicut parameters. These are tuned for the igor data and are not exposed as CLI arguments;
# only MULTICUT_BETAS is searched per model, on the validation block.
FOREGROUND_THRESHOLD = 0.5   # threshold on the foreground channel, gives the watershed / multicut mask
WS_THRESHOLD = 0.25          # threshold on the boundary channel for the watershed seeds
SIGMA_SEEDS = 2.0            # smoothing of the distance transform before the seeds are found
WEIGHTING_SCHEME = "all"     # weight the multicut edge costs by edge size
MULTICUT_BETAS = tuple(round(0.2 + 0.05 * i, 2) for i in range(11))  # 0.2 ... 0.7
MIN_SIZE = 2000             # minimum instance size, a property of the data rather than of the model


def segment_with_multicut(pred, beta_value):
    """Segment cells by multicut over a boundary map rag, restricted to the predicted foreground.
    """

    foreground, boundaries = pred

    # note: the mask of the elf watershed is a *keep* mask (True is kept) and has to be boolean,
    # the docstring in elf says otherwise but the implementation zeros out everything outside of it
    mask = foreground > FOREGROUND_THRESHOLD

    # compute the watershed per z-slice, the cells span all slices of a block
    watershed, _ = ws.stacked_watershed(
        boundaries, mask=mask, threshold=WS_THRESHOLD, sigma_seeds=SIGMA_SEEDS,
    )

    # compute the region adjacency graph
    rag = feats.compute_rag(watershed)

    # compute the edge costs from the boundary predictions,
    # column 0 is the mean boundary probability of an edge, column 1 its length
    features = feats.compute_boundary_mean_and_length(rag, watershed, boundaries)
    costs = mc.compute_edge_costs(
        features[:, 0],
        edge_sizes=features[:, -1],
        beta=beta_value,
        weighting_scheme=WEIGHTING_SCHEME,
    )

    # the masked out voxels have the watershed id 0, so node 0 is the background node.
    # every edge touching it is forced to be cut, so that background never merges into a cell.
    uv_ids = rag.uvIds()
    costs[(uv_ids == 0).any(axis=1)] = -np.abs(costs).max()

    node_labels = mc.multicut_kernighan_lin(rag, costs)

    # map the results back to pixels to obtain the final segmentation
    seg = feats.project_node_labels_to_pixels(rag, watershed, node_labels)
    seg[~mask] = 0

    return seg.astype("uint32")


def predict_and_cache(paths, pred_dir, model, args):
    """Run inference on all paths and cache predictions; skip if already on disk."""
    os.makedirs(pred_dir, exist_ok=True)
    for path in paths:
        ds_name = os.path.basename(path).split(".")[0]
        pred_path = os.path.join(pred_dir, f"{ds_name}.h5")
        if os.path.exists(pred_path):
            print(f"Prediction already cached for {ds_name}, skipping.")
            continue
        print(f"Predict and save prediction for {ds_name}")
        with open_file(path) as f:
            raw = f[args.raw_key][:].astype(np.float32)
        pred = predict(raw, model, args)
        with h5py.File(pred_path, 'w') as f:
            f.create_dataset("pred", data=pred, compression='gzip')


def grid_search(paths, pred_dir, label_key, multicut_betas):
    """Return the beta maximising the segmentation accuracy averaged over all validation blocks."""
    scores = {}

    for path in paths:
        ds_name = os.path.basename(path).split(".")[0]
        with open_file(path) as f:
            labels = f[label_key][:]
        with open_file(os.path.join(pred_dir, f"{ds_name}.h5")) as f:
            pred = f["pred"][:]

        for beta in multicut_betas:
            seg = size_filter(segment_with_multicut(pred, beta), MIN_SIZE)
            msa = mean_segmentation_accuracy(seg, labels)
            print(f"  {ds_name}: beta {beta} -> msa {msa}")
            scores.setdefault(beta, []).append(msa)

    # every setting has to have been scored on every validation block, otherwise the means
    # below would be averages over different numbers of blocks and not comparable
    incomplete = {setting: len(msas) for setting, msas in scores.items() if len(msas) != len(paths)}
    if incomplete:
        raise RuntimeError(f"Expected {len(paths)} scores per setting, got {incomplete}")

    # the best beta is chosen on the mean over all validation blocks, not on any single block
    mean_scores = {beta: float(np.mean(msas)) for beta, msas in scores.items()}
    best_beta = max(mean_scores, key=mean_scores.get)

    if len(paths) > 1:
        print(f"\nMean msa over {len(paths)} validation blocks:")
        for beta, msa in sorted(mean_scores.items(), key=lambda kv: -kv[1]):
            print(f"  beta {beta} -> mean msa {msa}")

    return best_beta, mean_scores[best_beta]


def evaluate_model(args):
    model = load_model(args)

    base_pred_dir = os.path.join(args.output_dir, "evaluation", "predictions", args.model_name)
    val_pred_dir = os.path.join(base_pred_dir, "val")
    test_pred_dir = os.path.join(base_pred_dir, "test")

    val_paths = get_paths(args.sup_input_dir, "val")
    test_paths = get_paths(args.sup_input_dir, "test")

    print(f"Testing multicut beta values: {MULTICUT_BETAS}")
    print(f"Minimum instance size: {MIN_SIZE}")

    # Phase 1: grid search on the validation set to find the best beta and minimum size
    print("\n--- Phase 1: beta grid search on validation set ---")
    predict_and_cache(val_paths, val_pred_dir, model, args)
    best_beta, best_val_msa = grid_search(val_paths, val_pred_dir, args.label_key, MULTICUT_BETAS)
    print(f"\nBest beta: {best_beta} (val msa: {best_val_msa})")
    if not args.store_pred:
        shutil.rmtree(val_pred_dir)

    # Phase 2: evaluate on the test set with the best parameters
    print(f"\n--- Phase 2: Evaluation on test set with beta {best_beta} ---")
    predict_and_cache(test_paths, test_pred_dir, model, args)

    all_scores = []
    for path in test_paths:
        ds_name = os.path.basename(path).split(".")[0]
        pred_path = os.path.join(test_pred_dir, f"{ds_name}.h5")

        with open_file(path) as f:
            labels = f[args.label_key][:]
        with open_file(pred_path) as f:
            pred = f["pred"][:]

        seg = size_filter(segment_with_multicut(pred, best_beta), MIN_SIZE)
        with h5py.File(pred_path, 'a') as f:
            if "seg" in f:
                del f["seg"]
            f.create_dataset("seg", data=seg, compression='gzip')

        if args.no_export:
            continue
        metrics_dict = evaluate_block(seg, labels)
        print(f"Evaluation scores for {ds_name}:", metrics_dict)
        all_scores.append(metrics_dict)
        export_name = f"{ds_name}_beta{best_beta}"
        export_results(metrics_dict, export_name, args)

    if all_scores and not args.no_export:
        export_average_results(all_scores, args)

    if not args.store_pred:
        shutil.rmtree(test_pred_dir)


if __name__ == "__main__":
    parser = configargparse.ArgumentParser()
    parser.add_argument("-c", "--config", is_config_file=True, help="config file path")

    parser.add_argument("--model_name", type=str, help="Name of the trained model")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to source model checkpoint")
    parser.add_argument("--unsup_input_dir", type=str, help="Path to unsupervised input data directory")
    parser.add_argument("--sup_input_dir", type=str, help="Path to supervised input data directory")
    parser.add_argument("--raw_key", type=str, help="Dataset key for raw data")
    parser.add_argument("--label_key", type=str, help="Dataset key for labels")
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
