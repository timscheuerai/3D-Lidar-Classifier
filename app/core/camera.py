"""Parse camera intrinsics and extrinsics from Polycam exports."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# ARKit/OpenGL to OpenCV conversion matrix (module-level constant).
# ARKit camera space: +X right, +Y up,   -Z forward (look direction)
# OpenCV camera space: +X right, +Y down, +Z forward (look direction)
# Negate rows 1 and 2 to flip Y (up→down) and Z (back→forward).
_ARKIT_TO_OPENCV = np.diag([1.0, -1.0, -1.0])


@dataclass
class CameraParams:
    """Camera parameters for a single frame."""

    intrinsics: np.ndarray   # (3, 3) camera matrix K
    extrinsics: np.ndarray   # (4, 4) camera-to-world transform
    width: int
    height: int
    image_path: Path | None = None  # path to corresponding RGB image

    @property
    def rotation(self) -> np.ndarray:
        """3x3 rotation matrix (world-to-camera, OpenCV convention)."""
        # extrinsics is camera-to-world (ARKit), inverse rotation = transpose
        R_arkit = self.extrinsics[:3, :3].T
        # Convert from ARKit camera space to OpenCV camera space
        return _ARKIT_TO_OPENCV @ R_arkit

    @property
    def translation(self) -> np.ndarray:
        """3x1 translation vector (world-to-camera, OpenCV convention)."""
        R = self.rotation  # already in OpenCV convention
        t_cam2world = self.extrinsics[:3, 3]
        return -R @ t_cam2world

    @property
    def world_to_camera(self) -> np.ndarray:
        """4x4 world-to-camera transform (OpenCV convention)."""
        w2c = np.eye(4)
        w2c[:3, :3] = self.rotation
        w2c[:3, 3] = self.translation
        return w2c


def parse_polycam_camera(
    camera_json_path: str | Path,
    image_path: str | Path | None = None,
) -> CameraParams:
    """Parse a Polycam camera JSON file.

    Polycam exports one JSON per frame with:
    - fx, fy, cx, cy: intrinsics (focal length + principal point in pixels)
    - width, height: image dimensions
    - t_00..t_23: 4x3 camera-to-world transform (row-major, last row [0,0,0,1] implicit)
    - blur_score: image quality metric (lower = more blur)

    The coordinate system is ARKit: Y-up, right-handed.
    """
    with open(camera_json_path) as f:
        cam = json.load(f)

    # Intrinsics
    K = np.array([
        [cam["fx"], 0.0,       cam["cx"]],
        [0.0,       cam["fy"], cam["cy"]],
        [0.0,       0.0,       1.0],
    ], dtype=np.float64)

    # Extrinsics — camera-to-world 4x4
    T = np.array([
        [cam["t_00"], cam["t_01"], cam["t_02"], cam["t_03"]],
        [cam["t_10"], cam["t_11"], cam["t_12"], cam["t_13"]],
        [cam["t_20"], cam["t_21"], cam["t_22"], cam["t_23"]],
        [0.0,         0.0,         0.0,         1.0],
    ], dtype=np.float64)

    img_path = Path(image_path) if image_path else None

    return CameraParams(
        intrinsics=K,
        extrinsics=T,
        width=int(cam["width"]),
        height=int(cam["height"]),
        image_path=img_path,
    )


def load_cameras_from_dir(
    cameras_dir: str | Path,
    images_dir: str | Path,
) -> list[CameraParams]:
    """Load all camera params from a directory of Polycam JSONs.

    Expects matching filenames between cameras/ and images/ dirs:
        cameras/frame_00000.json  ↔  images/frame_00000.jpg

    Returns cameras sorted by filename.
    """
    cameras_dir = Path(cameras_dir)
    images_dir = Path(images_dir)

    cameras: list[CameraParams] = []

    for json_path in sorted(cameras_dir.glob("*.json")):
        stem = json_path.stem
        # Try common image extensions
        img_path = None
        for ext in (".jpg", ".jpeg", ".png"):
            candidate = images_dir / f"{stem}{ext}"
            if candidate.exists():
                img_path = candidate
                break

        cam = parse_polycam_camera(json_path, image_path=img_path)
        cameras.append(cam)

    return cameras
