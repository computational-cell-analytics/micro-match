import os

import h5py
import numpy as np
from micro_match.util import open_file, get_paths


def compute_halo_size(labels, ignore_label=-1):
    """
    Computes halo thickness in z, y, x by finding the bounding box
    of all voxels != ignore_label.
    """
    valid = labels != ignore_label

    coords = np.where(valid)
    z_min, z_max = coords[0].min(), coords[0].max()
    y_min, y_max = coords[1].min(), coords[1].max()
    x_min, x_max = coords[2].min(), coords[2].max()

    return z_min, z_max, y_min, y_max, x_min, x_max


def cut_supervised_data(input_dir, split='train'):

    input_paths = get_paths(f"{input_dir}/unsupervised", split)

    for path in input_paths:
        print(f'Processing {path}')

        with open_file(path) as f:
            raw = f['volumes/raw'][:]
            labels = f['volumes/labels/nucleus_instance_labels'][:]

        print(f'raw shape: {raw.shape}')

        z_min, z_max, y_min, y_max, x_min, x_max = compute_halo_size(labels, ignore_label=-1)
        print(f'Computed halo: z_min={z_min}, z_max={z_max}, y_min={y_min}, y_max={y_max}, x_min={x_min}, x_max={x_max}')

        raw_crop = raw[z_min:z_max+1, y_min:y_max+1, x_min:x_max+1]
        labels_crop = labels[z_min:z_max+1, y_min:y_max+1, x_min:x_max+1]

        print(f'Cropped raw shape: {raw_crop.shape}')

        if os.path.exists(path):
            os.remove(path)

        with h5py.File(path, 'w') as f:
            f.create_dataset('volumes/raw', data=raw_crop, compression='gzip')
            f.create_dataset('volumes/labels/nucleus_instance_labels', data=labels_crop, compression='gzip')
        

if __name__ == '__main__':

    input_dir = "/mnt/lustre-rzg/workspaces/ws/nim00020/u19382-micromatch-data/nuclei_data/platy"
    # ignore label -1 as halo on each block, that needs to be cut
    cut_supervised_data(input_dir, split='train')
    cut_supervised_data(input_dir, split='val')
    # cut_supervised_data(input_dir, split='test')
