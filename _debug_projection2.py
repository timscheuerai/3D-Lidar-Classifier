import json, numpy as np
from pathlib import Path
import sys
sys.path.insert(0, "/Users/timscheuer/3D Lidar Labelling")

from app.core.ply_io import read_ply
from app.core.camera import parse_polycam_camera, load_cameras_from_dir

# Load first camera using the app's own parser
cam_dir = Path("/Users/timscheuer/3D Lidar Labelling/uploads/lidar_i0ayh87g/keyframes/cameras")
img_dir = Path("/Users/timscheuer/3D Lidar Labelling/uploads/lidar_i0ayh87g/keyframes/images")
cam_files = sorted(cam_dir.glob("*.json"))
cam = parse_polycam_camera(cam_files[0])

print("=== Camera (parsed by app code) ===")
print(f"Intrinsics K:\n{cam.intrinsics}")
print(f"Extrinsics (cam-to-world):\n{cam.extrinsics}")
print(f"Rotation (world-to-cam):\n{cam.rotation}")
print(f"Translation (world-to-cam): {cam.translation}")
print(f"Camera position (world): {cam.extrinsics[:3, 3]}")

# Load PLY
cloud = read_ply("/Users/timscheuer/3D Lidar Labelling/uploads/lidar_i0ayh87g/pointcloud.ply")
pts = cloud.xyz
print(f"\n=== Point Cloud ===")
print(f"N = {pts.shape[0]}")
print(f"x: [{pts[:,0].min():.3f}, {pts[:,0].max():.3f}]")
print(f"y: [{pts[:,1].min():.3f}, {pts[:,1].max():.3f}]")
print(f"z: [{pts[:,2].min():.3f}, {pts[:,2].max():.3f}]")
print(f"center: {pts.mean(axis=0)}")

# Check all cameras
all_cams = load_cameras_from_dir(cam_dir, img_dir)
print(f"\n=== All {len(all_cams)} cameras ===")
cam_positions = np.array([c.extrinsics[:3, 3] for c in all_cams])
print(f"Camera positions x: [{cam_positions[:,0].min():.3f}, {cam_positions[:,0].max():.3f}]")
print(f"Camera positions y: [{cam_positions[:,1].min():.3f}, {cam_positions[:,1].max():.3f}]")
print(f"Camera positions z: [{cam_positions[:,2].min():.3f}, {cam_positions[:,2].max():.3f}]")
print(f"Camera positions center: {cam_positions.mean(axis=0)}")

# The critical question: are the camera positions inside or near the point cloud bbox?
print(f"\n=== Coordinate overlap check ===")
pc_min = pts.min(axis=0)
pc_max = pts.max(axis=0)
cam_min = cam_positions.min(axis=0)
cam_max = cam_positions.max(axis=0)
print(f"PC bbox:  [{pc_min[0]:.3f},{pc_min[1]:.3f},{pc_min[2]:.3f}] to [{pc_max[0]:.3f},{pc_max[1]:.3f},{pc_max[2]:.3f}]")
print(f"Cam bbox: [{cam_min[0]:.3f},{cam_min[1]:.3f},{cam_min[2]:.3f}] to [{cam_max[0]:.3f},{cam_max[1]:.3f},{cam_max[2]:.3f}]")

# For each axis, check overlap
for i, axis in enumerate(['x', 'y', 'z']):
    overlap = min(pc_max[i], cam_max[i]) - max(pc_min[i], cam_min[i])
    print(f"  {axis}-axis overlap: {overlap:.3f} (PC range {pc_max[i]-pc_min[i]:.3f}, cam range {cam_max[i]-cam_min[i]:.3f})")

# Project using first camera
R = cam.rotation
t_vec = cam.translation
pts_cam = (R @ pts.T).T + t_vec

print(f"\n=== Projection from first camera ===")
print(f"Camera-space z: [{pts_cam[:,2].min():.3f}, {pts_cam[:,2].max():.3f}]")
in_front = pts_cam[:, 2] > 0
print(f"In front: {in_front.sum()} / {len(pts)}")

# Check depths of in-front points
if in_front.sum() > 0:
    z_front = pts_cam[in_front, 2]
    print(f"Depth of in-front points: median={np.median(z_front):.3f}, mean={z_front.mean():.3f}")
    
    # Close points (< 5m) are realistic for indoor scan
    close = z_front < 5.0
    print(f"Points closer than 5m: {close.sum()}")
    
    z = pts_cam[in_front, 2]
    u = cam.intrinsics[0,0] * pts_cam[in_front, 0] / z + cam.intrinsics[0,2]
    v = cam.intrinsics[1,1] * pts_cam[in_front, 1] / z + cam.intrinsics[1,2]
    
    in_bounds = (u >= 0) & (u < cam.width) & (v >= 0) & (v < cam.height)
    print(f"In bounds: {in_bounds.sum()}")
    
    # Check u, v distribution for close points
    close_mask = in_front.copy()
    close_idx = np.where(in_front)[0]
    close_mask[close_idx[~close]] = False
    
    z_c = pts_cam[close_mask, 2]
    u_c = cam.intrinsics[0,0] * pts_cam[close_mask, 0] / z_c + cam.intrinsics[0,2]
    v_c = cam.intrinsics[1,1] * pts_cam[close_mask, 1] / z_c + cam.intrinsics[1,2]
    in_bounds_c = (u_c >= 0) & (u_c < cam.width) & (v_c >= 0) & (v_c < cam.height)
    print(f"\nClose points (<5m): {close_mask.sum()}")
    print(f"  u range: [{u_c.min():.1f}, {u_c.max():.1f}]")
    print(f"  v range: [{v_c.min():.1f}, {v_c.max():.1f}]")
    print(f"  In bounds: {in_bounds_c.sum()}")

# Check the rotation matrix rows -- do they form a right-handed frame?
print(f"\n=== Coordinate system analysis ===")
cam2world = cam.extrinsics[:3, :3]
print(f"Camera right (world):   {cam2world[:, 0]}")
print(f"Camera up (world):      {cam2world[:, 1]}")
print(f"Camera forward (world): {cam2world[:, 2]}")

# The camera's Z axis (forward/look direction) in world space
look_dir = cam2world[:, 2]
print(f"\nCamera look direction (world): {look_dir}")

# Check: does the camera "look at" the point cloud center?
cam_pos = cam.extrinsics[:3, 3]
to_center = pts.mean(axis=0) - cam_pos
to_center_norm = to_center / np.linalg.norm(to_center)
dot = np.dot(look_dir, to_center_norm)
print(f"Vector from camera to PC center: {to_center}")
print(f"Normalized: {to_center_norm}")
print(f"Dot product (look_dir . to_center): {dot:.4f}")
print(f"Angle: {np.degrees(np.arccos(np.clip(dot, -1, 1))):.1f} degrees")

# Try multiple cameras
print(f"\n=== Multi-camera in-bounds summary ===")
for i in range(min(5, len(all_cams))):
    c = all_cams[i]
    R_i = c.rotation
    t_i = c.translation
    pts_c = (R_i @ pts.T).T + t_i
    front = pts_c[:, 2] > 0
    if front.sum() > 0:
        z_f = pts_c[front, 2]
        u_f = c.intrinsics[0,0] * pts_c[front, 0] / z_f + c.intrinsics[0,2]
        v_f = c.intrinsics[1,1] * pts_c[front, 1] / z_f + c.intrinsics[1,2]
        ib = (u_f >= 0) & (u_f < c.width) & (v_f >= 0) & (v_f < c.height)
        print(f"  Camera {i}: in_front={front.sum()}, in_bounds={ib.sum()}, cam_pos={c.extrinsics[:3,3]}")
    else:
        print(f"  Camera {i}: ALL behind camera")
