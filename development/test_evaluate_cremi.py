"""
Test the val-based beta grid search and test-set evaluation logic in
evaluate_cremi_model.py.

Uses the unet-from-scratch checkpoint and one block each from val/test
to keep runtime manageable. Predictions and results go to a temp directory
that is cleaned up afterwards.

Run from repo root:
    cd experiments/cremi
    python ../../development/test_evaluate_cremi.py
"""
import os
import sys
import shutil
import tempfile

import numpy as np
import torch_em

# Make evaluate_cremi_model importable
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments", "cremi"))

from evaluate_cremi_model import predict_and_cache, grid_search_beta, evaluate_block, export_results
from micro_match.util import get_unet_model

CHECKPOINT_PATH = (
    "/mnt/lustre-rzg/workspaces/ws/nim00020/u19382-micromatch"
    "/experiments/cremi/model_benchmarking/checkpoints/unet-from-scratch/best.pt"
)
DATA_DIR = (
    "/mnt/lustre-rzg/workspaces/ws/nim00020"
    "/u19382-micromatch-data/cremi/train_data/supervised"
)
VAL_FILE = "cremi_A_27_val_1.n5"
TEST_FILE = "cremi_A_27_test.n5"

MULTICUT_BETAS = np.array([0.5, 0.65, 0.8])


class Args:
    raw_key = "raw"
    label_key = "labels/neurons"
    ndim = 3
    backbone = None
    patch_shape = [24, 512, 512]
    output_dir = ""  # not seymour, so halo = [1, 64, 64]


def load_model():
    model = get_unet_model(ndim=3, out_channels=3)
    model = torch_em.util.load_model(checkpoint=CHECKPOINT_PATH, model=model, device="cpu")
    print("Model loaded from checkpoint.")
    return model


def test_evaluate_cremi():
    tmp_dir = tempfile.mkdtemp(prefix="test_eval_cremi_")
    print(f"Temp dir: {tmp_dir}")

    try:
        # Set up fake data dirs with symlinks to one block each
        fake_sup_dir = os.path.join(tmp_dir, "data")
        os.makedirs(os.path.join(fake_sup_dir, "val"))
        os.makedirs(os.path.join(fake_sup_dir, "test"))
        os.symlink(
            os.path.join(DATA_DIR, "val", VAL_FILE),
            os.path.join(fake_sup_dir, "val", VAL_FILE),
        )
        os.symlink(
            os.path.join(DATA_DIR, "test", TEST_FILE),
            os.path.join(fake_sup_dir, "test", TEST_FILE),
        )

        val_paths = [os.path.join(fake_sup_dir, "val", VAL_FILE)]
        test_paths = [os.path.join(fake_sup_dir, "test", TEST_FILE)]

        base_pred_dir = os.path.join(tmp_dir, "predictions", "unet-from-scratch")
        val_pred_dir = os.path.join(base_pred_dir, "val")
        test_pred_dir = os.path.join(base_pred_dir, "test")

        model = load_model()
        args = Args()

        # --- Phase 1: grid search on val ---
        print("\n--- Phase 1: grid search on val ---")
        predict_and_cache(val_paths, val_pred_dir, model, args)

        val_pred_file = os.path.join(val_pred_dir, VAL_FILE.replace(".n5", ".h5"))
        assert os.path.exists(val_pred_file), "Val prediction file was not created"
        print("PASS: val prediction file exists")

        best_beta, best_val_cs = grid_search_beta(
            val_paths, val_pred_dir, args.label_key, MULTICUT_BETAS
        )
        assert best_beta in MULTICUT_BETAS, f"best_beta {best_beta} not in tested betas"
        print(f"PASS: best_beta={np.round(best_beta, 2)}, val CREMI score={best_val_cs:.4f}")

        # --- Cleanup val predictions ---
        shutil.rmtree(val_pred_dir)
        assert not os.path.exists(val_pred_dir), "Val prediction dir was not deleted"
        print("PASS: val predictions deleted")

        # --- Phase 2: evaluate on test ---
        print("\n--- Phase 2: evaluation on test set ---")
        predict_and_cache(test_paths, test_pred_dir, model, args)

        test_pred_file = os.path.join(test_pred_dir, TEST_FILE.replace(".n5", ".h5"))
        assert os.path.exists(test_pred_file), "Test prediction file was not created"
        print("PASS: test prediction file exists")

        # Verify full metrics can be computed with the chosen beta
        import z5py, h5py
        from evaluate_cremi_model import segment_with_multicut

        with z5py.File(test_paths[0], "r") as f:
            labels = f[args.label_key][:]
        with h5py.File(test_pred_file, "r") as f:
            pred = f["pred"][:]

        seg = segment_with_multicut(pred, best_beta)
        metrics = evaluate_block(seg, labels)
        assert "cremi_score" in metrics and "msa" in metrics
        print(f"PASS: metrics computed — CREMI={metrics['cremi_score']:.4f}, MSA={metrics['msa']:.4f}")

        # Verify CSV export
        class ExportArgs:
            model_name = "unet-from-scratch"
            output_dir = tmp_dir

        export_results(metrics, f"cremi_A_beta{np.round(best_beta, 2)}", ExportArgs())
        csv_path = os.path.join(tmp_dir, "evaluation", "unet-from-scratch_test_results.csv")
        assert os.path.exists(csv_path), "CSV results file was not created"
        print(f"PASS: results CSV written to {csv_path}")

        print("\nAll tests passed.")

    finally:
        shutil.rmtree(tmp_dir)
        print(f"Cleaned up {tmp_dir}")


if __name__ == "__main__":
    test_evaluate_cremi()
