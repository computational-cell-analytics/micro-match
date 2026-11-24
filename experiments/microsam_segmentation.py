"""Zero-shot 3D automatic instance segmentation with micro_sam (muSAM-em) on the test split of a domain adaptation target.

Runs the same routine as micro_sam's automatic segmentation CLI (decoder-based AIS per z-slice, merged into 3D
instances) and stores the result at <output_dir>/evaluation/predictions/<model_name>/<ds_name>.tif,
which is where microsam_evaluation.py reads it from.
"""
import os

import configargparse
from micro_sam.v1.automatic_segmentation import automatic_instance_segmentation, get_predictor_and_segmenter

from micro_match.util import open_file, get_paths


def main(args):
    test_paths = get_paths(args.sup_input_dir, "test")
    export_dir = os.path.join(args.output_dir, "evaluation", "predictions", args.model_name)
    os.makedirs(export_dir, exist_ok=True)

    predictor, segmenter = get_predictor_and_segmenter(
        model_type=args.sam_model_type,
        segmentation_mode="ais",
        is_tiled=args.tile_shape is not None,
    )

    for path in test_paths:
        ds_name = os.path.basename(path).split(".")[0]
        output_path = os.path.join(export_dir, f"{ds_name}.tif")
        if os.path.exists(output_path):
            print("Segmentation exists already, skipping:", output_path)
            continue

        print("Processing:", path)
        with open_file(path, "r") as f:
            raw = f[args.raw_key][:]

        automatic_instance_segmentation(
            predictor=predictor,
            segmenter=segmenter,
            input_path=raw,
            output_path=output_path,
            ndim=3,
            tile_shape=args.tile_shape,
            halo=args.halo,
            batch_size=args.batch_size,
        )


if __name__ == "__main__":
    parser = configargparse.ArgumentParser()
    parser.add_argument("-c", "--config", is_config_file=True, help="config file path")

    parser.add_argument("--model_name", type=str, help="Name of the model, used for the prediction folder")
    parser.add_argument("--sup_input_dir", type=str, default=None, help="Path to supervised input data directory")
    parser.add_argument("--raw_key", type=str, help="Dataset key for raw data")
    parser.add_argument("--label_key", type=str, help="Dataset key for labels")
    parser.add_argument("--output_dir", type=str, help="Directory where outputs will be saved")

    parser.add_argument("--sam_model_type", type=str, default="vit_b_em_organelles", help="micro_sam model")
    parser.add_argument("--tile_shape", type=int, nargs=2, default=None, help="Tile shape (y, x), default: no tiling")
    parser.add_argument("--halo", type=int, nargs=2, default=None, help="Tile halo (y, x)")
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size for computing the embeddings")

    args = parser.parse_args()
    main(args)
