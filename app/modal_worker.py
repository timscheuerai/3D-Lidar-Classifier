"""Modal cloud GPU worker for PTv3 point cloud semantic segmentation.

Runs PTv3 (Point Transformer V3) inference on a CUDA GPU via Modal.
Replaces the old per-frame SAM2+CLIP parallel workers with a single
GPU function that processes the entire point cloud directly in 3D.

Architecture::

    run_ptv3_remote (A10G GPU)
       │
       ├─ Read PLY from bytes
       ├─ Preprocess: normalize + center + voxelize
       ├─ PTv3 forward pass (single batch)
       ├─ Upsample to original resolution
       ├─ KNN label smoothing
       └─ Return result ZIP (labeled.ply + colored.ply + labels.json)

Usage
-----
1. Install Modal:  ``pip install modal``
2. Authenticate:   ``modal token new``
3. Deploy:         ``modal deploy app/modal_worker.py``

The FastAPI backend calls the deployed function via
``modal.Function.from_name()`` when ``MODAL_ENABLED=true``.
"""

from __future__ import annotations

import modal

# ---------------------------------------------------------------------------
# Modal image: CUDA + PyTorch + spconv + torch-scatter + Pointcept
# ---------------------------------------------------------------------------

pipeline_image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.4.0-devel-ubuntu22.04",
        add_python="3.11",
    )
    .apt_install([
        "git",
        "libgl1-mesa-glx",
        "libglib2.0-0",
        "build-essential",
        "ninja-build",
    ])
    .pip_install(
        # Core (no CUDA dependency — install from regular PyPI)
        "numpy>=1.26.0",
        "scipy>=1.12.0",
        "Pillow>=10.0.0",
        "plyfile>=1.1",
        "open3d>=0.18.0",
        "huggingface_hub",
        "addict",
        "timm",
    )
    # PyTorch 2.5.0 + CUDA 12.4 (Pointcept's recommended setup)
    .run_commands(
        "pip install torch==2.5.0 torchvision==0.20.0 "
        "--index-url https://download.pytorch.org/whl/cu124"
    )
    # spconv for sparse convolution (prebuilt for CUDA 12.4)
    .pip_install("spconv-cu124")
    # PyG extensions from prebuilt wheels (must match torch 2.5.0 + cu124)
    .run_commands(
        "pip install pyg_lib torch_scatter torch_sparse torch_cluster torch_spline_conv "
        "-f https://data.pyg.org/whl/torch-2.5.0+cu124.html"
    )
    # Pointcept: clone repo, build pointops CUDA extension, add to Python path
    # TORCH_CUDA_ARCH_LIST covers A10G (8.6) and common GPUs; CXX=g++ avoids clang mismatch
    .run_commands(
        "git clone --depth 1 https://github.com/Pointcept/Pointcept.git /opt/pointcept",
        # Trim models/__init__.py to only import PTv3 + DefaultSegmentor.
        # This avoids pulling in timm, wandb, clip, MinkowskiEngine, etc.
        "printf '"
        "from .builder import build_model\\n"
        "from .default import DefaultSegmentor, DefaultClassifier\\n"
        "from .point_transformer_v3 import *\\n"
        "' > /opt/pointcept/pointcept/models/__init__.py",
        # Trim PTv3 __init__ to only import base model (skip sonata variant)
        "printf '"
        "from .point_transformer_v3m1_base import *\\n"
        "' > /opt/pointcept/pointcept/models/point_transformer_v3/__init__.py",
        # Remove top-level peft import from default.py (only used by LoRA variant)
        "sed -i 's/^from peft import.*$//' /opt/pointcept/pointcept/models/default.py",
        # Stub engines/hooks/__init__.py: modules.py imports HookBase from here,
        # but the default __init__ star-imports misc.py which unconditionally imports wandb.
        # We only need HookBase (a trivial base class), so replace the whole hooks package.
        "printf '"
        "from .builder import HOOKS\\n"
        "from .default import HookBase\\n"
        "' > /opt/pointcept/pointcept/engines/hooks/__init__.py",
        'cd /opt/pointcept/libs/pointops && CXX=g++ TORCH_CUDA_ARCH_LIST="7.5;8.0;8.6;8.9;9.0" python setup.py install',
        # Make pointcept importable as a package
        'echo "/opt/pointcept" > /usr/local/lib/python3.11/site-packages/pointcept.pth',
    )
    # Pre-download PTv3 checkpoint at image build time
    .run_commands(
        'python -c "'
        "from huggingface_hub import hf_hub_download; "
        "hf_hub_download("
        "'Pointcept/PointTransformerV3', "
        "'scannet200-semseg-pt-v3m1-0-base/model/model_best.pth'"
        "); "
        "print('PTv3 checkpoint cached.')"
        '"'
    )
    # Mount app/ source code into containers
    .add_local_dir(
        local_path="app",
        remote_path="/root/app",
    )
)

# ---------------------------------------------------------------------------
# Modal app
# ---------------------------------------------------------------------------

app = modal.App(
    name="lidar-labeller",
    image=pipeline_image,
)


# ---------------------------------------------------------------------------
# PTv3 GPU worker — processes entire point cloud in a single pass
# ---------------------------------------------------------------------------

@app.function(gpu="A10G", timeout=600)
def run_ptv3_remote(ply_bytes: bytes) -> dict:
    """Run PTv3 semantic segmentation on a PLY point cloud.

    Parameters
    ----------
    ply_bytes : bytes
        Raw PLY file bytes.

    Returns
    -------
    dict with:
        "result_zip": bytes — ZIP containing labeled.ply, colored.ply, labels.json
        "summary": dict — {n_points, n_labelled, label_distribution}
    """
    import json
    import logging
    import shutil
    import sys
    import tempfile
    import zipfile
    from collections import Counter
    from io import BytesIO
    from pathlib import Path

    if "/root" not in sys.path:
        sys.path.insert(0, "/root")

    import numpy as np
    import torch

    from app.core.ply_io import PointCloud, read_ply, write_colored_ply, write_ply
    from app.core.ptv3_preprocessor import preprocess_for_ptv3
    from app.core.ptv3_model import PTv3Segmenter
    from app.core.ptv3_postprocess import apply_knn_smoothing, upsample_predictions
    from app.core.scannet200_labels import (
        CLASS_NAMES,
        NUM_CLASSES,
        get_all_label_colors,
        get_label_name,
    )

    logger = logging.getLogger("ptv3_modal")
    logging.basicConfig(level=logging.INFO)

    logger.info(
        "PTv3 Modal worker started. CUDA available: %s, device count: %d",
        torch.cuda.is_available(),
        torch.cuda.device_count() if torch.cuda.is_available() else 0,
    )

    tmp_dir = tempfile.mkdtemp(prefix="ptv3_modal_")
    tmp_path = Path(tmp_dir)

    try:
        # --- Write PLY to temp file ---
        ply_path = tmp_path / "input.ply"
        ply_path.write_bytes(ply_bytes)

        # --- 1. Load point cloud ---
        logger.info("Loading point cloud...")
        cloud: PointCloud = read_ply(ply_path)
        n_points = cloud.xyz.shape[0]
        logger.info("Point cloud has %d points.", n_points)

        # --- 2. Preprocess ---
        logger.info("Preprocessing for PTv3 (grid_size=0.02)...")
        input_dict = preprocess_for_ptv3(
            xyz=cloud.xyz,
            rgb=cloud.rgb,
            grid_size=0.02,
        )
        logger.info("Voxelized to %d voxels.", input_dict["voxel_count"])

        # --- 3. PTv3 inference ---
        logger.info("Running PTv3 forward pass...")
        segmenter = PTv3Segmenter()
        voxel_preds, voxel_logits = segmenter.predict(input_dict)
        logger.info("Inference complete. Unique classes: %d", len(np.unique(voxel_preds)))

        # --- 4. Upsample + KNN smooth ---
        logger.info("Upsampling predictions to original resolution...")
        labels, confidences = upsample_predictions(
            voxel_preds=voxel_preds,
            voxel_logits=voxel_logits,
            inverse_indices=input_dict["inverse_indices"],
        )

        logger.info("Applying KNN label smoothing...")
        labels, confidences = apply_knn_smoothing(
            xyz=cloud.xyz,
            labels=labels,
            confidences=confidences,
            confidence_threshold=0.3,
            k=5,
            min_agreement=3,
        )

        cloud.labels = labels
        cloud.confidences = confidences

        # --- 5. Write outputs ---
        output_dir = tmp_path / "output"
        output_dir.mkdir()

        write_ply(output_dir / "labeled.ply", cloud, include_labels=True)

        palette = get_all_label_colors()
        write_colored_ply(output_dir / "colored.ply", cloud, label_colors=palette)

        label_id_to_name = {str(i): name for i, name in enumerate(CLASS_NAMES)}
        with open(output_dir / "labels.json", "w") as f:
            json.dump(label_id_to_name, f, indent=2)

        # --- Package result ZIP ---
        result_buf = BytesIO()
        with zipfile.ZipFile(result_buf, "w", zipfile.ZIP_DEFLATED) as zf:
            for fname in ("labeled.ply", "colored.ply", "labels.json"):
                fpath = output_dir / fname
                if fpath.exists():
                    zf.write(fpath, arcname=fname)

        n_labelled = int(np.sum(labels != -1))
        label_counts = Counter(int(l) for l in labels if l != -1)
        label_distribution = {
            get_label_name(lid): count
            for lid, count in sorted(label_counts.items())
            if 0 <= lid < NUM_CLASSES
        }

        logger.info(
            "Pipeline complete: %d / %d points labelled (%.1f%%).",
            n_labelled, n_points, 100.0 * n_labelled / max(n_points, 1),
        )

        return {
            "result_zip": result_buf.getvalue(),
            "summary": {
                "n_points": n_points,
                "n_labelled": n_labelled,
                "label_distribution": label_distribution,
            },
        }

    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Local entrypoint for testing: modal run app/modal_worker.py
# ---------------------------------------------------------------------------

@app.local_entrypoint()
def main():
    """Quick smoke test."""
    print("Modal PTv3 worker smoke test...")
    print("(To test with real data, use the FastAPI upload endpoint.)")
    try:
        result = run_ptv3_remote.remote(ply_bytes=b"not a real ply")
    except Exception as e:
        print(f"Expected error with dummy data: {e}")
        print("Container booted and function invoked successfully!")
