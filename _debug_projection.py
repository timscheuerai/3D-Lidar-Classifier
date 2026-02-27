import json, numpy as np
from pathlib import Path
import sys
sys.path.insert(0, "/Users/timscheuer/3D Lidar Labelling")

# Load first camera
cam_dir = Path("/Users/timscheuer/3D Lidar Labelling/uploads/lidar_i0ayh87g/keyframes/cameras")
cam_files = sorted(cam_dir.glob("*.json"))
cam_path = cam_files[0]
with open(cam_path) as f:
    cam = json.load(f)

# Build extrinsics (camera-to-world)
T = np.array([
    [cam["t_00"], cam["t_01"], cam["t_02"], cam["t_03"]],
    [cam["t_10"], cam["t_11"], cam["t_12"], cam["t_13"]],
    [cam["t_20"], cam["t_21"], cam["t_22"], cam["t_23"]],
    [0.0, 0.0, 0.0, 1.0],
], dtype=np.float64)

# Build intrinsics
K = np.array([
    [cam["fx"], 0.0, cam["cx"]],
    [0.0, cam["fy"], cam["cy"]],
    [0.0, 0.0, 1.0],
], dtype=np.float64)

# World-to-camera: R = T[:3,:3].T, t = -R @ T[:3,3]
R = T[:3, :3].T
t = -R @ T[:3, 3]

w = cam["width"]
h = cam["height"]

print(f"Camera JSON: {cam_path.name}")
print(f"Image dims: {w}x{h}")
print(f"K:\n{K}")
print(f"Camera-to-world T:\n{T}")
print(f"World-to-camera R:\n{R}")
print(f"World-to-camera t: {t}")
print(f"Camera position (world): {T[:3, 3]}")

# Check if rotation is orthogonal
print(f"R @ R.T (should be identity):\n{R @ R.T}")
print(f"det(R) = {np.linalg.det(R)}")

# Load PLY points
from app.core.ply_io import read_ply
cloud = read_ply("/Users/timscheuer/3D Lidar Labelling/uploads/lidar_i0ayh87g/pointcloud.ply")
pts = cloud.xyz
print(f"\nPoint cloud: {pts.shape[0]} points")
print(f"x range: [{pts[:,0].min():.3f}, {pts[:,0].max():.3f}]")
print(f"y range: [{pts[:,1].min():.3f}, {pts[:,1].max():.3f}]")
print(f"z range: [{pts[:,2].min():.3f}, {pts[:,2].max():.3f}]")
print(f"Point cloud center: {pts.mean(axis=0)}")

# Transform all points to camera space
pts_cam = (R @ pts.T).T + t
print(f"\nIn camera space:")
print(f"z range: [{pts_cam[:,2].min():.3f}, {pts_cam[:,2].max():.3f}]")
print(f"Points with z>0: {(pts_cam[:,2] > 0).sum()}")

# Project a subset to pixel coords
in_front = pts_cam[:, 2] > 0
pts_front = pts_cam[in_front]
z = pts_front[:, 2]
u = cam["fx"] * pts_front[:, 0] / z + cam["cx"]
v = cam["fy"] * pts_front[:, 1] / z + cam["cy"]
in_bounds = (u >= 0) & (u < w) & (v >= 0) & (v < h)
print(f"\nProjection test:")
print(f"u range: [{u.min():.1f}, {u.max():.1f}]")
print(f"v range: [{v.min():.1f}, {v.max():.1f}]")
print(f"Points in bounds: {in_bounds.sum()}")

# NOW CHECK: what if the PLY uses a DIFFERENT coordinate system?
# Polycam PLY exports might be in a different frame than ARKit cameras
# Try: flip Y axis (ARKit is Y-up, but PLY might be Z-up)
pts_flipped = pts.copy()
pts_flipped[:, 1] = -pts[:, 1]  # flip Y
pts_cam2 = (R @ pts_flipped.T).T + t
in_front2 = pts_cam2[:, 2] > 0
if in_front2.sum() > 0:
    pts_front2 = pts_cam2[in_front2]
    z2 = pts_front2[:, 2]
    u2 = cam["fx"] * pts_front2[:, 0] / z2 + cam["cx"]
    v2 = cam["fy"] * pts_front2[:, 1] / z2 + cam["cy"]
    in_bounds2 = (u2 >= 0) & (u2 < w) & (v2 >= 0) & (v2 < h)
    print(f"\nWith Y-flipped:")
    print(f"Points in front: {in_front2.sum()}")
    print(f"u range: [{u2.min():.1f}, {u2.max():.1f}]")
    print(f"v range: [{v2.min():.1f}, {v2.max():.1f}]")
    print(f"Points in bounds: {in_bounds2.sum()}")
else:
    print("\nWith Y-flipped: no points in front of camera")
