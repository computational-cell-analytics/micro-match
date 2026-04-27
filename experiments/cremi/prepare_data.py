import h5py
import z5py
from itertools import product


def main(input_dir, samples):

    for sample in samples:
        f = h5py.File(f"{input_dir}/sample_{sample}_padded_20160501.hdf", "r")
        raw = f["volumes/raw"]
        neurons = f["volumes/labels/neuron_ids"]
        clefts = f["volumes/labels/clefts"]

        print("Raw shape:", raw.shape)
        print("Neurons shape:", neurons.shape)
        print("Clefts shape:", clefts.shape)

        labels_offset = neurons.attrs.get("offset")
        labels_res = neurons.attrs.get("resolution")

        voxel_offset = labels_offset / labels_res
        print("Label voxel offset:", voxel_offset)

        labels_start = (labels_offset / labels_res).astype(int)
        labels_end = labels_start + neurons.shape

        z0, y0, x0 = labels_start
        z1, y1, x1 = labels_end

        print("Label bounding box in raw voxel coords:")
        print("z:", z0, z1)
        print("y:", y0, y1)
        print("x:", x0, x1)

        Z, Y, X = raw.shape

        z_splits = [(0, z0), (z0, z1), (z1, Z)]
        y_splits = [(0, y0), (y0, y1), (y1, Y)]
        x_splits = [(0, x0), (x0, x1), (x1, X)]

        counter = 1

        z_sum = 0
        y_sum = 0
        x_sum = 0

        for iz, iy, ix in product(range(3), range(3), range(3)):
            zs, ze = z_splits[iz]
            ys, ye = y_splits[iy]
            xs, xe = x_splits[ix]

            print(f"Block {iz}{iy}{ix} shape:", (int(ze - zs), int(ye - ys), int(xe - xs)))
            print(f"Coordinates: {zs} {ys} {xs} - {ze} {ye} {xe}")

            z_sum += (ze - zs)
            y_sum += (ye - ys)
            x_sum += (xe - xs)

            # if (iz == iy == ix == 1):
            #     print(f"Block {iz}{iy}{ix} with labels!")
            #     print("Save train blocks")
            #     with z5py.File(f"{input_dir}/train_data/supervised/train/cremi_{sample}_27_train_1.n5", "w") as f_out:
            #         f_out.create_dataset("raw", data=raw[zs:zs+64, ys:ys+512, xs:xs+512], compression="gzip")
            #         f_out.create_dataset("labels/neurons", data=neurons[:64, :512, :512], compression="gzip")
            #         f_out.create_dataset("labels/clefts", data=clefts[:64, :512, :512], compression="gzip")

            #     with z5py.File(f"{input_dir}/train_data/unsupervised/train/cremi_{sample}_27_train_1.n5", "w") as f_out:
            #         f_out.create_dataset("raw", data=raw[zs:zs+64, ys:ys+512, xs:xs+512], compression="gzip")

            #     with z5py.File(f"{input_dir}/train_data/supervised/train/cremi_{sample}_27_train_2.n5", "w") as f_out:
            #         f_out.create_dataset("raw", data=raw[zs:zs+64, ys:ye, xs+512:xe], compression="gzip")
            #         f_out.create_dataset("labels/neurons", data=neurons[:64, :, 512:], compression="gzip")
            #         f_out.create_dataset("labels/clefts", data=clefts[:64, :, 512:], compression="gzip")

            #     with z5py.File(f"{input_dir}/train_data/unsupervised/train/cremi_{sample}_27_train_2.n5", "w") as f_out:
            #         f_out.create_dataset("raw", data=raw[zs:zs+64, ys:ye, xs+512:xe], compression="gzip")

            #     print("Save val blocks")
            #     with z5py.File(f"{input_dir}/train_data/supervised/val/cremi_{sample}_27_val_1.n5", "w") as f_out:
            #         f_out.create_dataset("raw", data=raw[zs:zs+64, ys+512:ys+1024, xs:xs+512], compression="gzip")
            #         f_out.create_dataset("labels/neurons", data=neurons[:64, 512:1024, :512], compression="gzip")
            #         f_out.create_dataset("labels/clefts", data=clefts[:64, 512:1024, :512], compression="gzip")

            #     with z5py.File(f"{input_dir}/train_data/unsupervised/val/cremi_{sample}_27_val_1.n5", "w") as f_out:
            #         f_out.create_dataset("raw", data=raw[zs:zs+64, ys+512:ys+1024, xs:xs+512], compression="gzip")

            #     with z5py.File(f"{input_dir}/train_data/supervised/val/cremi_{sample}_27_val_2.n5", "w") as f_out:
            #         f_out.create_dataset("raw", data=raw[zs:zs+64, ys+1024:ye, xs:xs+512], compression="gzip")
            #         f_out.create_dataset("labels/neurons", data=neurons[:64, 1024:, :512], compression="gzip")
            #         f_out.create_dataset("labels/clefts", data=clefts[:64, 1024:, :512], compression="gzip")

            #     with z5py.File(f"{input_dir}/train_data/unsupervised/val/cremi_{sample}_27_val_2.n5", "w") as f_out:
            #         f_out.create_dataset("raw", data=raw[zs:zs+64, ys+1024:ye, xs:xs+512], compression="gzip")

            #     print("Save test block")
            #     with z5py.File(f"{input_dir}/train_data/supervised/test/cremi_{sample}_27_test.n5", "w") as f_out:
            #         f_out.create_dataset("raw", data=raw[zs+64:ze, ys:ye, xs:xe], compression="gzip")
            #         f_out.create_dataset("labels/neurons", data=neurons[64:, :, :], compression="gzip")
            #         f_out.create_dataset("labels/clefts", data=clefts[64:, :, :], compression="gzip")
            #     continue

            # if counter > 21:
            #     print(f"Save block {counter} for validation")
            #     with z5py.File(f"{input_dir}/train_data/unsupervised/val/cremi_{sample}_{counter}.n5", "w") as f_out:
            #         f_out.create_dataset("raw", data=raw[zs:ze, ys:ye, xs:xe], compression="gzip")
            # else:
            #     print(f"Save block {counter} for training")
            #     with z5py.File(f"{input_dir}/train_data/unsupervised/train/cremi_{sample}_{counter}.n5", "w") as f_out:
            #         f_out.create_dataset("raw", data=raw[zs:ze, ys:ye, xs:xe], compression="gzip")

            counter += 1

        print("Total z:", z_sum)
        print("Total y:", y_sum)
        print("Total x:", x_sum)

        print("Average z:", z_sum / 27)
        print("Average y:", y_sum / 27)
        print("Average x:", x_sum / 27)


if __name__ == "__main__":
    input_dir = "/mnt/lustre-rzg/workspaces/ws/nim00020/u19382-micromatch/cremi"
    main(input_dir, samples=["A", "B", "C"])
