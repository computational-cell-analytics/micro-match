import z5py


def main(input_dir):

    with z5py.File(f"{input_dir}/cremi_C_27_test.n5", 'a') as f:
        for name in ['raw', 'labels/neurons', 'labels/clefts']:
            slice9 = f[name][9].copy()
            f[name][10] = slice9


if __name__ == "__main__":
    input_dir = "/mnt/lustre-rzg/workspaces/ws/nim00020/u19382-micromatch-data/cremi/train_data/supervised/test"
    main(input_dir)
