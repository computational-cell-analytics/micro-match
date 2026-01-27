import kornia
import z5py
import napari


def main():
    with z5py.File(
        "/mnt/lustre-grete/usr/u19382/micro_match/seymour_data/unsupervised/train/data_block_1.n5",
        "r",
    ) as f:
        raw = f["raw"]

    patch_2d = raw[1, 0:256, 0:256]
    print(patch_2d.shape)

    flip = kornia.augmentation.RandomHorizontalFlip()
    patch_2d_aug = flip(patch_2d)

    patch_2d_inv = flip.inverse(patch_2d_aug)

    v = napari.Viewer()
    v.add_image(patch_2d)
    v.add_image(patch_2d_aug)
    v.add_image(patch_2d_inv)
    napari.run()


if __name__ == "__main__":
    main()
