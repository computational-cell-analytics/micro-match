import os
import shutil
import z5py
import h5py
from glob import glob
import argparse


def _copy_group(src, dst):
    for key in src.keys():
        item = src[key]
        if hasattr(item, "keys"):  # group
            grp = dst.require_group(key)
            _copy_group(item, grp)
        else:  # dataset
            dst.create_dataset(key, data=item[:], compression="gzip")


def convert_to_h5(input_dir):
    input_files = glob(f"{input_dir}/**/*.n5", recursive=True)
    for input_file in input_files:
        output_file = input_file.replace(".n5", ".h5")
        with z5py.File(input_file, "r") as f_in, h5py.File(output_file, "w") as f_out:
            _copy_group(f_in, f_out)
        if os.path.isdir(input_file):  # z5py N5 files are directories
            shutil.rmtree(input_file)
        else:
            os.remove(input_file)
        print(f"Converted {input_file} -> {output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", "--input_dir", type=str, help="Path to input data directory")

    args = parser.parse_args()

    convert_to_h5(input_dir=args.input_dir)
