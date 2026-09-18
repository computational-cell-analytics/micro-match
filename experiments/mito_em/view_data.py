import napari
from micro_match.util import open_file


def main():
    input_path = "/Users/marei/git-repositories/micro-match/experiments"

    with open_file(f"{input_path}/mito_em/mossy/train_data/supervised/train/me2-mossy_train02_sup.n5") as f:
        raw = f["raw"][:]
        labels = f["labels"][:]
        # seg = f["seg"][:]

    with open_file("/Users/marei/me2-macro_test01_empanada.h5") as f_out:
        print(list(f_out.keys()))
        seg = f_out["seg"][:]

    v = napari.Viewer()
    v.add_image(raw, name='raw')
    v.add_labels(labels, name='labels')
    v.add_labels(seg, name='segmentation')
    napari.run()


if __name__ == "__main__":
    main()
