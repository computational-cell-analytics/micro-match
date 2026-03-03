import numpy as np
import skimage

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

    Works with arbitrary (non-sequential) label IDs, e.g. [34, 57, 1, 59].
    """

    def __init__(self, class_ids):
        """
        Args:
            class_ids:
                - None: infer from labels at runtime
                - int: number of classes (NOT recommended for sparse labels)
                - sequence of ints: explicit label IDs (recommended)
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

class PredictMembrane():
    """
    Mask specified class IDs in a label array.

    Args:
        class_ids dict( label_collective : [label_membrane, label_lumen])
    """

    def __init__(self, class_ids_dict):
        self.class_ids_dict = class_ids_dict

    def __call__(self, labels: np.ndarray) -> np.ndarray:

        label_out = labels.copy()

        for lbl_collective, (lbl_membrane, lbl_lumen) in self.class_ids_dict.items():

            if np.any(labels == lbl_collective):

                collective = (labels == lbl_collective)

                boundaries = skimage.segmentation.find_boundaries(
                    collective,
                    connectivity=3,
                    mode="inner",
                    background=0,
                )

                pred_lum = collective & ~boundaries
                pred_memb = boundaries

                # write predictions back into label map
                label_out[pred_lum] = lbl_membrane
                label_out[pred_memb] = lbl_lumen

        return label_out

