# Sample Data

Place Polycam exports here for testing. Expected structure:

```
sample_data/
  my_scan/
    pointcloud.ply
    images/
      frame_00000.jpg
      frame_00001.jpg
      ...
    cameras/
      frame_00000.json
      frame_00001.json
      ...
```

## How to export from Polycam

1. Enable **Developer Mode** in Polycam settings (before capturing)
2. Capture your scan
3. Export → select **Raw Data** to get images + camera poses
4. Export → select **PLY** for the point cloud
5. Place both in a folder under `sample_data/`
