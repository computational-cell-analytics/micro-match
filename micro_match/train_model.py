import configargparse
from glob import glob
import os
import torch
import torch_em
import torch_em.self_training as self_training
from data_loader import get_supervised_loader, get_unsupervised_loader

# def get_model():
#     ...


def train_micro_match(args):

    # unsup_train_paths = glob(os.path.join(args.unsup_input_dir, "train", "*.n5"))
    # print(unsup_train_paths)
    # unsupervised_train_loader = get_unsupervised_loader(
    #     data_paths=unsup_train_paths,
    #     raw_key=args.raw_key,
    #     ndim=2,
    #     patch_shape=args.patch_shape,
    #     batch_size=args.batch_size,
    #     n_samples=args.n_samples_train
    # )

    # unsup_val_paths = glob(os.path.join(args.unsup_input_dir, "val", "*.n5"))
    # unsupervised_train_loader = get_unsupervised_loader(
    #     data_paths=unsup_val_paths,
    #     raw_key=args.raw_key,
    #     ndim=2,
    #     patch_shape=args.patch_shape,
    #     batch_size=args.batch_size,
    #     n_samples=args.n_samples_train
    # )

    sup_train_paths = glob(os.path.join(args.sup_input_dir, "train", "*.n5"))
    sup_train_loader = get_supervised_loader(
        data_paths=sup_train_paths,
        raw_key=args.raw_key,
        label_key=args.label_key,
        ndim=2,
        patch_shape=args.patch_shape,
        batch_size=args.batch_size,
        n_samples=args.n_samples_train
    )

    sup_val_paths = glob(os.path.join(args.sup_input_dir, "val", "*.n5"))
    sup_val_loader = get_supervised_loader(
        data_paths=sup_val_paths,
        raw_key=args.raw_key,
        label_key=args.label_key,
        ndim=2,
        patch_shape=args.patch_shape,
        batch_size=args.batch_size,
        n_samples=args.n_samples_val
    )

    # model = get_model()


if __name__ == "__main__":
    parser = configargparse.ArgumentParser()
    parser.add_argument("-c", "--config", is_config_file=True, help="config file path")

    parser.add_argument("--unsup_input_dir", type=str, help="Path to unsupervised input data directory")
    parser.add_argument("--sup_input_dir", type=str, help="Path to supervised input data directory")
    parser.add_argument("--raw_key", type=str, help="Dataset key for raw data")
    parser.add_argument("--label_key", type=str, help="Dataset key for labels")
    parser.add_argument("--output_dir", type=str, help="Directory where outputs will be saved")

    parser.add_argument("--patch_shape", type=int, nargs=3, help="Patch shape as three integers")
    parser.add_argument("--batch_size", type=int, help="Training batch size")
    parser.add_argument("--n_samples_train", type=int, help="Number of training samples")
    parser.add_argument("--n_samples_val", type=int, help="Number of validation samples")

    args = parser.parse_args()

    train_micro_match(args)
