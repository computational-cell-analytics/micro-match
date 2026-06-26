import numpy as np
from os import listdir
from os.path import isfile, join
from skimage.transform import resize
import pandas as pd

def identity(x):
    """Identity transformation.

    This is a helper function to skip data normalization when finetuning SAM.
    Data normalization is performed within the model and should thus be skipped as
    a preprocessing step in training.
    """
    return np.clip(x, 0.0, 255.0)

def json_to_one_to_one_mapping(label_json: dict) -> dict:

    one_to_one = {}

    for collective_label, original_labels in label_json.items():
        collective_label = int(collective_label)

        for lbl in original_labels:
            if lbl in one_to_one:
                raise ValueError(
                    f"Label {lbl} is mapped twice "
                    f"(existing: {one_to_one[lbl]}, new: {collective_label})"
                )
            one_to_one[lbl] = collective_label

    return one_to_one


class OneHotSparceTransform:
    """
    Compute one-hot encoding from semantic segmentation labels.

    Works with arbitrary (non-sequential) label id [34, 57, 1, 59].
    """

    def __init__(self, class_ids):
        """
        Args:
            class_ids:
                - None: infer from labels at runtime
                - List: output one hot labels for selected classes
        """
        if isinstance(class_ids, int):
            raise ValueError(
                "Passing an int assumes sequential labels. "
                "Provide explicit class_ids for sparse labels."
            )

        self.class_ids = list(class_ids) if class_ids is not None else None
        self._id_to_index = None

    def __call__(self, labels: np.ndarray) -> np.ndarray:
        """
        Args:
            labels: ndarray of shape (H, W) or (D, H, W)

        Returns:
            one_hot: ndarray of shape (C, ...) where C = len(class_ids)
        """
        # Infer class IDs if not provided
        if self.class_ids is None:
            class_ids = np.unique(labels)
        else:
            class_ids = np.asarray(self.class_ids)

        n_classes = len(class_ids)

        # Build label → channel mapping
        id_to_index = {int(cid): i for i, cid in enumerate(class_ids)}
        self._id_to_index = id_to_index  # store for later use

        if n_classes == 1:
            for class_id, _ in id_to_index.items():
                return (labels == class_id).astype(np.float32)

        else:
            one_hot = np.zeros((n_classes,) + labels.shape, dtype=np.float32)

            for class_id, channel in id_to_index.items():
                one_hot[channel] = (labels == class_id)

        return one_hot

    @property
    def id_to_index(self):
        """Mapping from label value → channel index."""
        return self._id_to_index

class GroupLabels():
    """
    Mask specified class IDs in a label array.

    Args:
        class_ids dict( old label: new label) dict can have same values (new labels), but only unique keys.
    """

    def __init__(self,
                 class_ids_dict: dict,
                 class_ids: list = [],
                 one_hot = False):
        self.class_ids_dict = json_to_one_to_one_mapping(class_ids_dict)
        self.class_ids = class_ids
        self.flag = one_hot
        self.one_hot_transform = OneHotSparceTransform(class_ids)

    def __call__(self, labels: np.ndarray) -> np.ndarray:

        label_out = labels.copy()

        for old_lbl, new_lbl in self.class_ids_dict.items():

            if np.any(label_out == old_lbl):

                mask = (label_out == old_lbl)
                label_out[mask] = new_lbl

        if self.flag:
            label_out = self.one_hot_transform(label_out)

        return label_out

def extract_paths(df, key):
    return df['file_paths'][df['split'] == key].to_list()

def prepare_data_paths(data_dir,
                       data_csv,
                       class_id,
                       key):
    avalible_crops_set = set(
        [join(data_dir, f) for f in listdir(data_dir) if isfile(join(data_dir, f))])
    data_allocation_df = pd.read_csv(data_csv, index_col=None)

    if class_id is None:
        print('Whole dataset is returned.')
        data_allocation_df = data_allocation_df.loc[:, ["split", "file_name"]]
    elif class_id in data_allocation_df.columns:
        data_allocation_df = data_allocation_df[data_allocation_df[class_id]].loc[:, ["split", "file_name"]]
    elif str(class_id) in data_allocation_df.columns:
        data_allocation_df = data_allocation_df[data_allocation_df[str(class_id)]].loc[:, ["split", "file_name"]]
    else:
        data_allocation_df = None
        print('Missing column with target label (bool column for each crop if crop contain that label)')

    data_allocation_df["file_paths"] = data_allocation_df["file_name"].apply(
        lambda filename: join(data_dir, filename)
    )

    crops_set = extract_paths(data_allocation_df, key)
    crops = list(set(crops_set) & avalible_crops_set)

    return crops

def get_stratification_col(stratify_col, data_csv_path, paths):
    data_csv = pd.read_csv(data_csv_path, index_col=None)
    if stratify_col:
        crops = [x.split("/")[-1] for x in paths]
        dataset_list = data_csv.loc[
            data_csv["file_name"].isin(crops),
            stratify_col
        ].tolist()
    else:
        dataset_list = None
    return dataset_list

def resize_crop(raw_block, target_scale, input_scale, dtype):
    if target_scale is None:
        return raw_block, input_scale

    input_scale = np.array(input_scale)
    target_scale = np.array(target_scale)

    if np.allclose(input_scale, target_scale):
        return raw_block, input_scale

    scale_factors = input_scale / target_scale
    in_shape = np.array(raw_block.shape)
    out_shape = np.round(in_shape * scale_factors).astype(int)

    # Prevent extreme upscaling
    if np.any(out_shape / in_shape >= 4):
        print("Skipping block due to extreme resize ratio")
        return None

    if np.all(in_shape == out_shape):
        return raw_block, input_scale

    raw_block = raw_block.astype(np.float32)

    resized = resize(
        raw_block,
        tuple(out_shape),
        order=1,
        preserve_range=True,
        anti_aliasing=False,
    ).astype(dtype)

    return resized