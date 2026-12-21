import os
from pathlib import Path
import configargparse

from supervised_warmup import train_supervised, train_da_supervised


if __name__ == "__main__":
    parser = configargparse.ArgumentParser()
    parser.add_argument("-c", "--config", is_config_file=True, help="config file path")

    parser.add_argument("--model_name", type=str, help="Name of the trained model")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to source model checkpoint")
    parser.add_argument("--unsup_input_dir", type=str, help="Path to unsupervised input data directory")
    parser.add_argument("--sup_input_dir", type=str, default=None, help="Path to supervised input data directory")
    parser.add_argument("--raw_key", type=str, help="Dataset key for raw data")
    parser.add_argument("--label_key", type=str, help="Dataset key for labels")
    parser.add_argument("--output_dir", type=str, help="Directory where outputs will be saved")

    parser.add_argument(
        "--domain_adaptation", action="store_true", default=False, help="Enable domain adaptation"
    )
    parser.add_argument("--sup_warm_up_iterations", type=int, default=0, help="Supervised training warm-up iterations")
    parser.add_argument("--da_unsup_input_dir", type=str, default=None, help="Path to unsupervised input directory")
    parser.add_argument("--da_sup_input_dir", type=str, default=None, help="Path to supervised input directory")
    parser.add_argument("--da_raw_key", type=str, default=None, help="Dataset key for raw data")
    parser.add_argument("--da_label_key", type=str, default=None, help="Dataset key for labels")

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
    parser.add_argument("--eval_input_dir", type=str, default=None, help="Path to evaluation input directory")

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    print("Start training with the following arguments:\n", args)

    warmup_ckpt = f"{args.output_dir}/checkpoints/{args.model_name}-warmup/best.pt"

    if args.checkpoint is None and (args.domain_adaptation or args.sup_warm_up_iterations > 0):
        args.checkpoint = warmup_ckpt

    if args.checkpoint is not None and Path(args.checkpoint).exists():
        print(f"Warm-up checkpoint exists: {args.checkpoint}, jump directly to semi-supervised training")

    elif args.domain_adaptation:
        assert args.sup_warm_up_iterations > 0, "Supervised iterations must be greater than 0 for domain adaptation"
        print(f"Start supervised training for {args.sup_warm_up_iterations} iterations...")
        train_da_supervised(args)
        args.checkpoint = warmup_ckpt

    elif not args.domain_adaptation and args.sup_warm_up_iterations > 0:
        print(f"Start supervised warm-up training for {args.sup_warm_up_iterations} iterations...")
        train_supervised(args)
        args.checkpoint = warmup_ckpt
