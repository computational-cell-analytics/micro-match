from typing import Any, Dict
import shutil
import torch
import h5py
import numpy as np
import pandas as pd
import configargparse
import os
from tqdm import tqdm

import torch_em
from micro_sam.v1.training.util import identity
from torch_em.util.prediction import predict_with_halo
import elf.segmentation.multicut as mc
import elf.segmentation.features as feats
import elf.segmentation.watershed as ws

from micro_match.util import open_file, get_paths, get_unetr_model, get_unet_model, normalize_percentile_to_0_1, normalize_percentile_to_0_255
from elf.evaluation import matching, mean_segmentation_accuracy, cremi_score


def load_model(args):
    """
    Load a pre-trained model from a checkpoint file.
    """
    if args.backbone is not None:
        model = get_unetr_model(
            ndim=args.ndim,
            backbone=args.backbone,
            model_type=args.model_type,
            decoder=args.decoder,
            out_channels=args.out_channels,
        )
    else:
        model = get_unet_model(ndim=args.ndim, out_channels=args.out_channels)

    checkpoint_path = f"{args.output_dir}/checkpoints/{args.model_name}/best.pt"
    model = torch_em.util.load_model(checkpoint=checkpoint_path, model=model, device='cpu')
    return model


def predict(data, model, args):
    """
    Run a prediction using a trained model on the given data.
    """

    gpu_ids = ["cuda"] if torch.cuda.is_available() else ["cpu"]
    if "seymour" in args.output_dir:
        halo = [1, 0, 0]
    else:
        halo = [1, 64, 64]

    block_shape = [p - 2*h for p, h in zip(args.patch_shape, halo)]
    print(f"halo: {halo}, block shape: {block_shape}")

    if args.backbone in ("sam2", "dinov2", "dinov3"):
        preprocess_3d = normalize_percentile_to_0_1
    elif args.backbone is not None:
        preprocess_3d = normalize_percentile_to_0_255
    else:
        preprocess_3d = None

    pred = predict_with_halo(
        data,
        model,
        gpu_ids=gpu_ids,
        block_shape=block_shape,
        halo=halo,
        preprocess=preprocess_3d,
    )
    return pred


def segment_with_multicut(pred, beta_value):
    """
    Segment neurites from affinity predictions using a multicut approach.
    """

    aff_z, aff_y, aff_x = pred

    watershed = np.zeros_like(aff_z, dtype='uint64')
    offset = 0

    # compute watershed per z-slice
    for z in tqdm(range(watershed.shape[0]), desc="Computing watershed per z-slice"):
        aff_xy_max = np.maximum(aff_y[z], aff_x[z])
        wsz, max_id = ws.distance_transform_watershed(aff_xy_max, threshold=.5, sigma_seeds=2.)
        wsz += offset
        offset += max_id
        watershed[z] = wsz

    # compute the region adjacency graph
    rag = feats.compute_rag(watershed)

    # compute the edge costs
    features = feats.compute_affinity_features(rag, watershed, pred, offsets=[[-1, 0, 0], [0, -1, 0], [0, 0, -1]])
    costs = features[:, 0]
    edge_sizes = features[:, -1]

    # in addition, we weight the costs by the size of the corresponding edge
    # for z and xy edges
    z_edges = feats.compute_z_edge_mask(rag, watershed)
    xy_edges = np.logical_not(z_edges)
    edge_populations = [z_edges, xy_edges]

    costs = mc.transform_probabilities_to_costs(
        costs,
        beta=beta_value,  # grid: 0.5 - 0.8 in 0.05 steps
        edge_sizes=edge_sizes,
        edge_populations=edge_populations
    )

    print("Min:", costs.min())
    print("Max:", costs.max())

    node_labels = mc.multicut_kernighan_lin(rag, costs)

    # map the results back to pixels to obtain the final segmentation
    seg = feats.project_node_labels_to_pixels(rag, watershed, node_labels)

    return seg


def evaluate_block(
    seg: np.ndarray,
    labels: np.ndarray,
    thresholds: np.ndarray = np.arange(0.5, 1.0, 0.05),
) -> Dict[str, Any]:
    """
    Compute all required statistics for a *single* segmentation block.
    """
    if seg.shape != labels.shape:
        raise ValueError("segmentation and labels must have the same shape")

    msa, accuracies = mean_segmentation_accuracy(
        segmentation=seg,
        groundtruth=labels,
        thresholds=thresholds,
        return_accuracies=True,
    )

    stats = matching(segmentation=seg, groundtruth=labels, threshold=0.5, criterion="iou", ignore_label=0)

    vis, vim, ari, cs = cremi_score(segmentation=seg, groundtruth=labels)

    pred_count = len(set(seg.flatten())) - (1 if 0 in seg else 0)
    actual_count = len(set(labels.flatten())) - (1 if 0 in labels else 0)

    out = {}
    out["f1"] = stats["f1"]
    out["precision"] = stats["precision"]
    out["recall"] = stats["recall"]
    out["cremi_score"] = cs
    for i, thr in enumerate(thresholds):
        out[f"accuracy_{str(np.round(thr, 2))}"] = accuracies[i]
    out["msa"] = msa
    out["#pred"] = pred_count
    out["#actual"] = actual_count

    return out


def export_results(
    scores_dict,
    ds_name,
    args,
):
    export_path = f"{args.output_dir}/evaluation"
    os.makedirs(export_path, exist_ok=True)
    output_path = f"{export_path}/{args.model_name}_test_results.csv"
    print("Evaluation results are saved to:", output_path)

    if os.path.exists(output_path):
        results = pd.read_csv(output_path)
    else:
        results = None

    res = pd.DataFrame([scores_dict])
    res.insert(0, "dataset", ds_name)

    if results is None:
        results = res
    else:
        results = pd.concat([results, res])
    results.to_csv(output_path, index=False)


def export_average_results(all_scores, args):
    """
    all_scores: list of dictionaries
    """

    # Collect numeric keys (ignore ratio column)
    numeric_keys = [
        k for k in all_scores[0].keys()
        if k != "#pred" and k != "#actual"
    ]

    # Stack values per key
    avg_scores = {}

    for key in numeric_keys:
        values = [score[key] for score in all_scores]
        avg_scores[key] = float(np.mean(values))

    if "#pred" in all_scores[0]:
        avg_scores["#pred"] = sum(score["#pred"] for score in all_scores)
    if "#actual" in all_scores[0]:
        avg_scores["#actual"] = sum(score["#actual"] for score in all_scores)

    print(
        f"\nAverage evaluation results across all datasets "
        f"for {args.model_name}:\n{avg_scores}"
    )

    export_results(avg_scores, "all-averaged", args)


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


def grid_search_beta(paths, pred_dir, label_key, multicut_betas):
    """Return the beta minimising average CREMI score across paths."""
    cs_beta = []
    for beta in multicut_betas:
        print(f"Beta = {np.round(beta, 2)}")
        cs_blocks = []
        for path in paths:
            ds_name = os.path.basename(path).split(".")[0]
            with open_file(path) as f:
                labels = f[label_key][:]
            with open_file(os.path.join(pred_dir, f"{ds_name}.h5")) as f:
                pred = f["pred"][:]
            seg = segment_with_multicut(pred, beta)
            _, _, _, cs = cremi_score(segmentation=seg, groundtruth=labels)
            print(f"  cremi score for {ds_name}: {cs}")
            cs_blocks.append(cs)
        avg_cs = np.mean(cs_blocks)
        print(f"Average cremi score for beta {np.round(beta, 2)}: {avg_cs}")
        cs_beta.append(avg_cs)

    best_idx = np.argmin(cs_beta)
    return multicut_betas[best_idx], cs_beta[best_idx]


def evaluate_model(args):
    model = load_model(args)

    base_pred_dir = os.path.join(args.output_dir, "evaluation", "predictions", args.model_name)
    val_pred_dir = os.path.join(base_pred_dir, "val")
    test_pred_dir = os.path.join(base_pred_dir, "test")

    val_paths = get_paths(args.sup_input_dir, "val")
    test_paths = get_paths(args.sup_input_dir, "test")
    if not val_paths or not test_paths:
        raise RuntimeError(f"No .n5/.h5 files found in {args.sup_input_dir}/val or /test")

    multicut_betas = np.arange(0.5, 0.95, 0.05)
    print(f"Testing multicut beta values: {multicut_betas}")

    # Phase 1: grid search on validation set to find best beta
    print("\n--- Phase 1: Beta grid search on validation set ---")
    predict_and_cache(val_paths, val_pred_dir, model, args)
    best_beta, best_val_cs = grid_search_beta(val_paths, val_pred_dir, args.label_key, multicut_betas)
    print(f"\nBest beta: {np.round(best_beta, 2)} (val CREMI score: {best_val_cs})")
    shutil.rmtree(val_pred_dir)

    # Phase 2: evaluate on test set with best beta
    print(f"\n--- Phase 2: Evaluation on test set with best beta ({np.round(best_beta, 2)}) ---")
    predict_and_cache(test_paths, test_pred_dir, model, args)

    all_scores = []
    for path in test_paths:
        ds_name = os.path.basename(path).split(".")[0]
        pred_path = os.path.join(test_pred_dir, f"{ds_name}.h5")

        with open_file(path) as f:
            labels = f[args.label_key][:]
        with open_file(pred_path) as f:
            pred = f["pred"][:]

        seg = segment_with_multicut(pred, best_beta)
        with h5py.File(pred_path, 'a') as f:
            if "seg" in f:
                del f["seg"]
            f.create_dataset("seg", data=seg, compression='gzip')

        if args.no_export:
            continue
        metrics_dict = evaluate_block(seg, labels)
        print(f"Evaluation scores for {ds_name}:", metrics_dict)
        all_scores.append(metrics_dict)
        export_name = f"{ds_name}_beta{np.round(best_beta, 2)}"
        export_results(metrics_dict, export_name, args)

    if all_scores and not args.no_export:
        export_average_results(all_scores, args)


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
        "--separate_backward", action="store_true", default=False,
        help="Backpropagate supervised and unsupervised loss separately to reduce peak memory"
    )
    parser.add_argument(
        "--mask_channel", type=int, default=None, help="Output channel used for the confidence mask"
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
