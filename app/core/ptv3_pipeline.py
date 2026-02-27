"""PTv3 pipeline orchestrator — end-to-end point cloud semantic segmentation.

Replaces the old SAM2+CLIP 2D->3D lifting pipeline with direct 3D inference
using Point Transformer V3 (PTv3) pretrained on ScanNet200.

Pipeline:
    1. Load PLY via ply_io.read_ply
    2. Preprocess via ptv3_preprocessor
    3. PTv3 inference via ptv3_model
    4. Upsample + KNN smooth via ptv3_postprocess
    5. Write labeled.ply, colored.ply, labels.json via ply_io
"""

from __future__ import annotations

import json
import logging
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable

import numpy as np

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

logger = logging.getLogger(__name__)


def run_ptv3_pipeline(
    ply_path: str | Path,
    output_dir: str | Path | None = None,
    progress_callback: Callable[[dict], None] | None = None,
    grid_size: float = 0.02,
    confidence_threshold: float = 0.3,
    knn_neighbors: int = 5,
    knn_min_agreement: int = 3,
    checkpoint_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run the full PTv3 semantic segmentation pipeline on a PLY point cloud.

    Parameters
    ----------
    ply_path : str | Path
        Path to the input PLY file.
    output_dir : str | Path | None
        Directory for output files. If None, uses the PLY file's parent directory.
    progress_callback : callable | None
        Optional callback for progress updates. Called with a dict containing:
        "stage", "message", "percent".
    grid_size : float
        Voxel grid size for preprocessing.
    confidence_threshold : float
        Minimum confidence for KNN smoothing.
    knn_neighbors : int
        Number of neighbours for KNN label propagation.
    knn_min_agreement : int
        Minimum agreement threshold for KNN propagation.
    checkpoint_path : str | Path | None
        Optional local path to PTv3 checkpoint. If None, downloads from HuggingFace.

    Returns
    -------
    dict with result summary:
        "labeled_ply": str — path to labeled PLY
        "colored_ply": str — path to color-coded PLY
        "labels_json": str — path to label mapping JSON
        "n_points": int — total point count
        "n_labelled": int — number of labelled points
        "label_distribution": dict — label name -> count
    """
    ply_path = Path(ply_path)
    if output_dir is None:
        output_dir = ply_path.parent / "output"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    def _progress(stage: str, message: str, percent: int) -> None:
        if progress_callback is not None:
            progress_callback({
                "stage": stage,
                "message": message,
                "percent": percent,
            })

    t0 = time.time()

    # ------------------------------------------------------------------
    # 1. Load PLY
    # ------------------------------------------------------------------
    _progress("loading", "Loading point cloud...", 5)
    logger.info("Loading point cloud from %s...", ply_path)
    cloud: PointCloud = read_ply(ply_path)
    n_points = cloud.xyz.shape[0]
    logger.info("Loaded %d points.", n_points)

    # ------------------------------------------------------------------
    # 2. Preprocess
    # ------------------------------------------------------------------
    _progress("preprocessing", "Voxelizing point cloud...", 15)
    logger.info("Preprocessing for PTv3...")
    input_dict = preprocess_for_ptv3(
        xyz=cloud.xyz,
        rgb=cloud.rgb,
        grid_size=grid_size,
    )

    # ------------------------------------------------------------------
    # 3. PTv3 inference
    # ------------------------------------------------------------------
    _progress("inference", "Running PTv3 inference (CUDA)...", 30)
    logger.info("Running PTv3 inference...")
    segmenter = PTv3Segmenter(checkpoint_path=checkpoint_path)
    voxel_preds, voxel_logits = segmenter.predict(input_dict)

    # ------------------------------------------------------------------
    # 4. Upsample + KNN smooth
    # ------------------------------------------------------------------
    _progress("postprocessing", "Upsampling predictions...", 70)
    logger.info("Upsampling voxel predictions to original resolution...")
    labels, confidences = upsample_predictions(
        voxel_preds=voxel_preds,
        voxel_logits=voxel_logits,
        inverse_indices=input_dict["inverse_indices"],
    )

    _progress("postprocessing", "Applying KNN smoothing...", 80)
    logger.info("Applying KNN label smoothing...")
    labels, confidences = apply_knn_smoothing(
        xyz=cloud.xyz,
        labels=labels,
        confidences=confidences,
        confidence_threshold=confidence_threshold,
        k=knn_neighbors,
        min_agreement=knn_min_agreement,
    )

    cloud.labels = labels
    cloud.confidences = confidences

    # ------------------------------------------------------------------
    # 5. Write outputs
    # ------------------------------------------------------------------
    _progress("writing", "Writing output files...", 90)
    logger.info("Writing output files to %s...", output_dir)

    labeled_ply_path = output_dir / "labeled.ply"
    colored_ply_path = output_dir / "colored.ply"
    labels_json_path = output_dir / "labels.json"

    write_ply(labeled_ply_path, cloud, include_labels=True)

    palette = get_all_label_colors()
    write_colored_ply(colored_ply_path, cloud, label_colors=palette)

    label_id_to_name = {str(i): name for i, name in enumerate(CLASS_NAMES)}
    with open(labels_json_path, "w") as f:
        json.dump(label_id_to_name, f, indent=2)

    # ------------------------------------------------------------------
    # Summary statistics
    # ------------------------------------------------------------------
    n_labelled = int(np.sum(labels != -1))
    label_counts = Counter(int(l) for l in labels if l != -1)
    label_distribution = {
        get_label_name(lid): count
        for lid, count in sorted(label_counts.items())
        if 0 <= lid < NUM_CLASSES
    }

    elapsed = time.time() - t0
    logger.info(
        "PTv3 pipeline complete in %.1fs: %d / %d points labelled (%.1f%%). "
        "Unique classes: %d.",
        elapsed,
        n_labelled,
        n_points,
        100.0 * n_labelled / max(n_points, 1),
        len(label_distribution),
    )

    _progress("done", "Done!", 100)

    return {
        "labeled_ply": str(labeled_ply_path),
        "colored_ply": str(colored_ply_path),
        "labels_json": str(labels_json_path),
        "n_points": n_points,
        "n_labelled": n_labelled,
        "label_distribution": label_distribution,
    }
