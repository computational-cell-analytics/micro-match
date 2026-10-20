import z5py
from glob import glob
import numpy as np
from micro_match.util import open_file


def cut_supervised_data(input_path):

    print(f'Processing {input_path}')
    ds_name = input_path.split('/')[-1].split('.')[0]
    with open_file(input_path) as f:
        raw = f['raw']
        labels = f['labels']

    print(f'raw shape: {raw.shape}')
    z_end = raw.shape[0]
    z_span = 50

    z_blocks = np.ceil(z_end / z_span).astype(int)

    for i in range(z_blocks):
        z0 = i * z_span
        z1 = min((i + 1) * z_span, z_end)
        print(f'Crop: z={z0}:{z1}, y=0:{raw.shape[1]}, x=0:{raw.shape[2]}')

        raw_crop = raw[z0:z1, :, :]
        labels_crop = labels[z0:z1, :, :]

        print(f"Save block {ds_name}_{i+1}.n5 with shape {raw_crop.shape}")
        with z5py.File(f"/mnt/lustre-rzg/workspaces/ws/nim00020/u19382-micromatch-data/mito_emv2/n5_data/pyra/train_data/supervised/test/{ds_name}_{i+1}.n5", 'w') as f:
            f.create_dataset('raw', data=raw_crop, compression='gzip')
            f.create_dataset('labels', data=labels_crop, compression='gzip')


if __name__ == '__main__':

    input_path = '/mnt/lustre-rzg/workspaces/ws/nim00020/u19382-micromatch-data/mito_emv2/n5_data/pyra/train_data/supervised/test/whole_block/me2-pyra_test01.n5'
    cut_supervised_data(input_path)
