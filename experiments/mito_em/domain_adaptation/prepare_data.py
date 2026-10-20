import z5py
import numpy as np
from micro_match.util import open_file, get_paths


def cut_supervised_data(input_dir, split='train'):

    input_paths = get_paths(f"{input_dir}/unsupervised", split)

    for path in input_paths:
        print(f'Processing {path}')
        ds_name = path.split('/')[-1].split('.')[0]
        with open_file(path) as f:
            raw = f['raw']
            labels = f['labels']

        print(f'raw shape: {raw.shape}')

        if "macro" in input_dir or "sperm" in input_dir:
            raw_crop = raw[:64, :512, :512]
            labels_crop = labels[:64, :512, :512]
            print('Crop: z=0:64, y=0:512, x=0:512')
        else:
            z, y, x = raw.shape
            dz, dy, dx = 64, 512, 512

            z0 = np.floor((z - dz) // 2)
            y0 = np.floor((y - dy) // 2)
            x0 = np.floor((x - dx) // 2)

            print(f'Crop: z={z0}:{z0+dz}, y={y0}:{y0+dy}, x={x0}:{x0+dx}')

            raw_crop = raw[z0:z0+dz, y0:y0+dy, x0:x0+dx]
            labels_crop = labels[z0:z0+dz, y0:y0+dy, x0:x0+dx]

        with z5py.File(f"{input_dir}/supervised/{split}/{ds_name}_sup.n5", 'w') as f:
            f.create_dataset('raw', data=raw_crop, compression='gzip')
            f.create_dataset('labels', data=labels_crop, compression='gzip')
        break  # only process one dataset for supervised set


if __name__ == '__main__':

    datasets = ["macro"] #["beta", "jurkat", "macro", "mossy", "podo", "pyra", "sperm", "stem"]

    for dataset in datasets:
        input_dir = f'/mnt/lustre-rzg/workspaces/ws/nim00020/u19382-micromatch-data/mito_emv2/n5_data/{dataset}/train_data'
        cut_supervised_data(input_dir, split='train')
        cut_supervised_data(input_dir, split='val')
