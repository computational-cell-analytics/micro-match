import h5py
from glob import glob
import numpy as np


def cut_supervised_data(input_dir, split='train'):

    input_paths = glob(f"{input_dir}/unsupervised/{split}/*.h5")

    for path in input_paths:
        print(f'Processing {path}')
        ds_name = path.split('/')[-1].split('.')[0]
        with h5py.File(path, 'r') as f:
            raw = f['raw'][:]
            labels = f['labels/nuclei'][:]

        print(f'raw shape: {raw.shape}')

        z, y, x = raw.shape
        dz, dy, dx = 64, 512, 512

        z0 = np.floor((z - dz) // 2)
        y0 = np.floor((y - dy) // 2)
        x0 = np.floor((x - dx) // 2)

        print(f'Crop: z={z0}:{z0+dz}, y={y0}:{y0+dy}, x={x0}:{x0+dx}')

        raw_crop = raw[z0:z0+dz, y0:y0+dy, x0:x0+dx]
        labels_crop = labels[z0:z0+dz, y0:y0+dy, x0:x0+dx]

        with h5py.File(f"{input_dir}/supervised/{split}/{ds_name}_sup.h5", 'w') as f:
            f.create_dataset('raw', data=raw_crop, compression='gzip')
            f.create_dataset('labels/nuclei', data=labels_crop, compression='gzip')
        break  # only process one dataset for supervised set


if __name__ == '__main__':

    input_dir = "/mnt/lustre-rzg/workspaces/ws/nim00020/u19382-micromatch/nuclei_data/platy/supervised"
    # ignore label -1 as halo on each block, that needs to be cut
    cut_supervised_data(input_dir, split='train')
    cut_supervised_data(input_dir, split='val')
