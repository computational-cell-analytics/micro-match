import torch
import torch_em


class MicroMatchTrainer(torch_em.trainer.DefaultTrainer):
    """
    Trainer for semi-supervised learning and domain adaptation following the UniMatch v2 framework.
    """