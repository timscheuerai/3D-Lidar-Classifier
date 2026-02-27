"""PTv3 (Point Transformer V3) model wrapper for ScanNet200 semantic segmentation.

Loads pretrained weights from HuggingFace and runs inference on preprocessed
point cloud data. Requires CUDA — raises RuntimeError on MPS/CPU.

Checkpoint: Pointcept/PointTransformerV3 scannet200-semseg-pt-v3m1-0-base
Model architecture: DefaultSegmentorV2 (PTv3 encoder + decoder, 200 output classes)
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch

logger = logging.getLogger(__name__)

# HuggingFace checkpoint location
HF_REPO_ID = "Pointcept/PointTransformerV3"
HF_FILENAME = "scannet200-semseg-pt-v3m1-0-base/model/model_best.pth"

# Number of output classes
NUM_CLASSES = 200


class PTv3Segmenter:
    """PTv3 semantic segmentation model with lazy loading.

    The model is downloaded from HuggingFace on first use and cached locally.
    Requires CUDA for inference (custom CUDA kernels in pointops/spconv).

    Usage::

        segmenter = PTv3Segmenter()
        class_indices, logits = segmenter.predict(preprocessed_dict)
    """

    def __init__(self, checkpoint_path: str | Path | None = None):
        """Initialize the segmenter.

        Parameters
        ----------
        checkpoint_path : str | Path | None
            Path to a local checkpoint file. If None, downloads from HuggingFace.
        """
        self._model = None
        self._checkpoint_path = checkpoint_path
        self._device = None

    def _ensure_cuda(self) -> torch.device:
        """Verify CUDA is available — PTv3 requires custom CUDA kernels."""
        if not torch.cuda.is_available():
            raise RuntimeError(
                "PTv3 requires a CUDA GPU. Custom CUDA kernels (pointops, spconv) "
                "cannot run on MPS or CPU. Use Modal cloud GPU for inference."
            )
        device = torch.device("cuda")
        self._device = device
        return device

    def _download_checkpoint(self) -> Path:
        """Download the PTv3 checkpoint from HuggingFace Hub."""
        from huggingface_hub import hf_hub_download

        logger.info("Downloading PTv3 checkpoint from HuggingFace...")
        path = hf_hub_download(
            repo_id=HF_REPO_ID,
            filename=HF_FILENAME,
        )
        logger.info("Checkpoint downloaded to: %s", path)
        return Path(path)

    def _build_model(self) -> torch.nn.Module:
        """Build the PTv3 DefaultSegmentorV2 architecture.

        This constructs the model architecture matching Pointcept's config
        for scannet200-semseg-pt-v3m1-0-base.
        """
        # Import Pointcept model components
        # These are available when pointcept is installed from source
        from pointcept.models import build_model
        from addict import Dict as AttrDict

        # Model config matching Pointcept's scannet200 PTv3 base config
        model_cfg = AttrDict(
            type="DefaultSegmentorV2",
            num_classes=NUM_CLASSES,
            backbone_out_channels=64,
            backbone=AttrDict(
                type="PT-v3m1",
                in_channels=6,
                order=["z", "z-trans", "hilbert", "hilbert-trans"],
                stride=(2, 2, 2, 2),
                enc_depths=(2, 2, 2, 6, 2),
                enc_channels=(32, 64, 128, 256, 512),
                enc_num_head=(2, 4, 8, 16, 32),
                enc_patch_size=(1024, 1024, 1024, 1024, 1024),
                dec_depths=(2, 2, 2, 2),
                dec_channels=(64, 64, 128, 256),
                dec_num_head=(4, 4, 8, 16),
                dec_patch_size=(1024, 1024, 1024, 1024),
                mlp_ratio=4,
                qkv_bias=True,
                qk_scale=None,
                attn_drop=0.0,
                proj_drop=0.0,
                drop_path=0.3,
                shuffle_orders=True,
                pre_norm=True,
                enable_rpe=False,
                enable_flash=False,
                upcast_attention=False,
                upcast_softmax=False,
                enc_mode=False,
                pdnorm_bn=False,
                pdnorm_ln=False,
                pdnorm_decouple=True,
                pdnorm_adaptive=False,
                pdnorm_affine=True,
                pdnorm_conditions=("ScanNet", "S3DIS", "Structured3D"),
            ),
            criteria=[
                AttrDict(type="CrossEntropyLoss", weight=None, ignore_index=-1),
            ],
        )

        model = build_model(model_cfg)
        return model

    def _load_model(self) -> torch.nn.Module:
        """Load model weights from checkpoint."""
        device = self._ensure_cuda()

        # Get checkpoint path
        if self._checkpoint_path is not None:
            ckpt_path = Path(self._checkpoint_path)
        else:
            ckpt_path = self._download_checkpoint()

        logger.info("Building PTv3 model architecture...")
        model = self._build_model()

        logger.info("Loading checkpoint: %s", ckpt_path)
        state_dict = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)

        # Handle DDP state_dict: strip "module." prefix from keys
        if "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]

        cleaned = {}
        for k, v in state_dict.items():
            new_key = k.replace("module.", "") if k.startswith("module.") else k
            cleaned[new_key] = v

        # Load weights (strict=False to handle minor mismatches)
        missing, unexpected = model.load_state_dict(cleaned, strict=False)
        if missing:
            logger.warning("Missing keys in checkpoint: %s", missing[:5])
        if unexpected:
            logger.warning("Unexpected keys in checkpoint: %s", unexpected[:5])

        model = model.to(device)
        model.eval()

        logger.info(
            "PTv3 model loaded on %s. Parameters: %.1fM",
            device,
            sum(p.numel() for p in model.parameters()) / 1e6,
        )

        return model

    def predict(self, input_dict: dict) -> tuple[np.ndarray, np.ndarray]:
        """Run PTv3 inference on preprocessed point cloud data.

        Parameters
        ----------
        input_dict : dict
            Preprocessed data from ``ptv3_preprocessor.preprocess_for_ptv3()``.
            Must contain: "coord", "grid_coord", "feat", "offset".

        Returns
        -------
        class_indices : np.ndarray, shape (M,), dtype int32
            Predicted class index for each voxel point.
        logits : np.ndarray, shape (M, 200), dtype float32
            Raw logits for each voxel point across all 200 classes.
        """
        # Lazy load model
        if self._model is None:
            self._model = self._load_model()

        device = self._device

        # Prepare input batch — combine coord + feat as the input feature
        coord = input_dict["coord"].to(device)
        grid_coord = input_dict["grid_coord"].to(device)
        feat = input_dict["feat"].to(device)
        offset = input_dict["offset"].to(device)

        # PTv3 expects feat to include both coord and color
        # Input channels = 6 (xyz + rgb)
        combined_feat = torch.cat([coord, feat], dim=1)  # (M, 6)

        batch_dict = {
            "coord": coord,
            "grid_coord": grid_coord,
            "feat": combined_feat,
            "offset": offset,
        }

        logger.info("Running PTv3 forward pass on %d voxels...", coord.shape[0])

        with torch.no_grad():
            output = self._model(batch_dict)

        # Extract logits from model output
        seg_logits = output["seg_logits"]  # (M, 200)

        # Get class predictions
        class_indices = seg_logits.argmax(dim=1).cpu().numpy().astype(np.int32)
        logits = seg_logits.cpu().numpy().astype(np.float32)

        logger.info(
            "PTv3 inference complete. Unique classes predicted: %d",
            len(np.unique(class_indices)),
        )

        return class_indices, logits
