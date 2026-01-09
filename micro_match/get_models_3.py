# model_loading.py

from pathlib import Path
import pooch
from typing import Optional, Literal, Dict, Any
from pydantic import BaseModel
import torch

from torch_em.model.unetr import UNETR, UNETR3D
from micro_sam import util
from micro_sam.instance_segmentation import get_unetr


# -----------------------------
# 1. CONFIG SCHEMA
# -----------------------------

class ModelConfig(BaseModel):
    backbone: Literal["sam", "sam2", "dinov3"]
    model_type: str  # e.g., "vit_b", "vit_b_lm", "hvit_b"
    spatial_dims: int = 2  # 2 or 3
    out_channels: int = 3
    final_activation: str = "Sigmoid"
    use_skip_connection: bool = False
    use_sam_stats: bool = True
    use_dino_stats: bool = False
    resize_input: bool = True
    use_strip_pooling: bool = False
    checkpoint_path: Optional[str] = None
    download_if_missing: bool = True
    device: str = "cuda"


# -----------------------------
# 2. MODEL FACTORY CLASS
# -----------------------------

class ModelFactory:
    """Factory class to create UNETR models with 2D/3D support and multiple backbones."""

    def __init__(self, cache_dir: Optional[str] = None):
        self.cache_dir = Path(cache_dir or pooch.os_cache("micro_match/dinov3_models"))
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _download_checkpoint(self, model_type: str) -> str:
        urls = {"vit_b": "https://owncloud.gwdg.de/index.php/s/PvTzG3fdo2pnNCz/download"}
        hashes = {"vit_b": "73cec8be7427c8655ceced13ce62f6e20a1fa90d1b4d4a550df17a1144081a7c"}

        if model_type not in urls:
            raise ValueError(f"No download URL for model_type: {model_type}")

        url = urls[model_type]
        known_hash = hashes[model_type]
        fname = f"{model_type}.pth"
        path = self.cache_dir / fname

        if not path.exists():
            print(f"Downloading {model_type} checkpoint to {path}")
            pooch.retrieve(url=url, known_hash=known_hash, fname=fname, path=self.cache_dir, progressbar=True)
        else:
            print(f"Using existing checkpoint: {path}")

        return str(path)

    def _create_sam_model(self, config: ModelConfig) -> torch.nn.Module:
        predictor = util.get_sam_model(model_type=config.model_type)
        model = UNETR(
            backbone="sam",
            encoder=predictor.model.image_encoder,
            out_channels=config.out_channels,
            use_sam_stats=config.use_sam_stats,
            final_activation=config.final_activation,
            use_skip_connection=config.use_skip_connection,
        )
        return model

    def _create_sam2_model(self, config: ModelConfig) -> torch.nn.Module:
        model = UNETR3D(
            backbone="sam2",
            encoder=config.model_type,
            encoder_checkpoint=config.checkpoint_path,
            out_channels=config.out_channels,
            final_activation=config.final_activation,
            use_strip_pooling=config.use_strip_pooling,
            use_skip_connection=config.use_skip_connection,
        )
        return model

    def _create_dinov3_model(self, config: ModelConfig) -> torch.nn.Module:
        if config.spatial_dims != 2:
            raise ValueError("DINOv3 only supports 2D input.")
        checkpoint = config.checkpoint_path or self._download_checkpoint(config.model_type)
        model = UNETR(
            backbone="dinov3",
            encoder=config.model_type,
            encoder_checkpoint=checkpoint,
            out_channels=config.out_channels,
            use_dino_stats=config.use_dino_stats,
            final_activation=config.final_activation,
            use_skip_connection=config.use_skip_connection,
            resize_input=config.resize_input,
        )
        return model

    def create_model(self, config: ModelConfig) -> torch.nn.Module:
        """Create model based on config."""
        if config.backbone == "sam":
            if config.spatial_dims != 2:
                raise ValueError("SAM only supports 2D.")
            model = self._create_sam_model(config)
        elif config.backbone == "sam2":
            model = self._create_sam2_model(config)
        elif config.backbone == "dinov3":
            model = self._create_dinov3_model(config)
        else:
            raise ValueError(f"Unsupported backbone: {config.backbone}")

        device = config.device
        if not torch.cuda.is_available() and device == "cuda":
            print("CUDA not available, using CPU.")
            device = "cpu"
        model.to(device)

        return model


if __name__ == "__main__":
    # Create factory
    factory = ModelFactory()

    # Create model
    config = ModelConfig(
        backbone="sam",
        model_type="vit_b_lm",
        spatial_dims=2,
        out_channels=3,
        download_if_missing=True,
    )

    model = factory.create_model(config)

    # Or use convenience methods
    model_2d = factory.get_2d_UNETR("sam")
    model_3d = factory.get_3d_UNETR("sam2")