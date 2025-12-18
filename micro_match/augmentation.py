import torch
import kornia
import kornia.augmentation as K


DEFAULT_WEAK_AUGMENTATIONS = [
    K.RandomHorizontalFlip(p=1.0),
    K.RandomRotation90(times=1),
]

DEFAULT_STRONG_AUGMENTATIONS = [
    K.RandomHorizontalFlip(),
    K.RandomRotation90(times=1),
]


class InvertibleAugmenter(torch.nn.Module):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def get_augmentations(
        self,
        aug_list
    ) -> K.AugmentationSequential:

        return K.AugmentationSequential(
            *aug_list,
            data_keys=["input"],
        )

    def _select_trafo(self, aug_type="weak"):
        if aug_type == "strong":
            trafo = DEFAULT_STRONG_AUGMENTATIONS
        elif aug_type == "weak":
            trafo = DEFAULT_WEAK_AUGMENTATIONS
        else:
            raise ValueError(f"aug_type must be 'weak' or 'strong', got {aug_type}")

        trafo = self.get_augmentations(trafo)
        return trafo

    def _reset_weak(self):
        self.weak_trafo = None
        self.weak_params = None

    def weak_transform(self, x):
        # Step 1: Select the augmentations from a pool of augmentations at random
        self.weak_trafo = self._select_trafo(aug_type="weak")

        # Step 2: Apply the transform
        x_w = self.weak_trafo(x)
        self.weak_params = self.weak_trafo._params

        return x_w

    def weak_reverse_transform(self, out: torch.Tensor) -> torch.Tensor:

        pred_w_inv = self.weak_trafo.inverse(out, params=self.weak_params)
        # pred_w_inv = inv(out)

        # self._reset_weak()
        return pred_w_inv

    def _reset_strong(self):
        self.strong_trafo1 = None
        self.strong_params1 = None

        self.strong_trafo2 = None
        self.strong_params2 = None

    def strong_transform(self, x):
        # Step 1: Select the augmentations from a pool of augmentations at random
        self.strong_trafo1 = self._select_trafo(aug_type="strong")
        self.strong_trafo2 = self._select_trafo(aug_type="strong")

        # Step 2: Apply the transform
        x_s1 = self.strong_trafo1(x)
        x_s2 = self.strong_trafo2(x)

        self.strong_params1 = self.strong_trafo1._params
        self.strong_params2 = self.strong_trafo2._params

        return x_s1, x_s2

    def strong_reverse_transform(self, out1: torch.Tensor,  out2: torch.Tensor) -> torch.Tensor:

        pred_s1_inv = self.strong_trafo1.inverse(out1, params=self.strong_params1)
        pred_s2_inv = self.strong_trafo2.inverse(out2, params=self.strong_params2)

        # self._reset_strong()
        return pred_s1_inv, pred_s2_inv

    def reset_all(self):
        self._reset_weak()
        self._reset_strong()
