import z5py
from glob import glob


def cut_supervised_data(input_dir, split='train'):

    input_paths = glob(f"{input_dir}/unsupervised/{split}/*.n5")

    for path in input_paths:
        print(f'Processing {path}')
        ds_name = path.split('/')[-1].split('.')[0]
        with z5py.File(path, 'r') as f:
            raw = f['raw']
            labels = f['labels']

        print(f'raw shape: {raw.shape}')

        with z5py.File(f"{input_dir}/supervised/{split}/{ds_name}_sup.n5", 'w') as f:
            f.create_dataset('raw', data=raw[:64, :512, :512], compression='gzip')
            f.create_dataset('labels', data=labels[:64, :512, :512], compression='gzip')
        break  # only process one dataset for supervised set


if __name__ == '__main__':

    datasets = ["beta", "jurkat", "mossy", "pyra", "sperm", "stem"]

    for dataset in datasets:
        input_dir = f'/mnt/lustre-rzg/workspaces/ws/nim00020/u19382-micromatch/mito_emv2/n5_data/{dataset}/train_data'
        cut_supervised_data(input_dir, split='train')
        cut_supervised_data(input_dir, split='val')
