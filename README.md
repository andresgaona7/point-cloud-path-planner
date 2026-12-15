# point-cloud-path-planner

Generate surface-following tool paths from a 3D point cloud: scan a part, slice
the measured surface into parallel passes, attach a surface normal to every
point, and export target poses that a robot program can follow back and forth.

This is a clean, dependency-free reimplementation of the path-planning core of
a prototype I built in 2019 for camera-based weld inspection and spray painting
with a 6-axis industrial robot. The prototype used an Intel RealSense depth
camera, PCL (through `pclpy`) and a PyQt5 interface. This repository keeps the
algorithm and replaces the camera with a synthetic scan, so it runs anywhere.

Project write-up: **[From Point Clouds to Automatic Robot Paths](https://andresgaona7.github.io/posts/post_01/)**

## What the code shows

The **slicer** moves a flat sheet through the scan at a fixed spacing. For each
sheet position it:

1. **selects a band**: the points within a small distance of the sheet;
2. **keeps the surface boundary**: one point per small step along the pass,
   taken from the side that faces the tool (the 90th percentile rather than the
   extreme point, so one noisy point cannot pull the path off the part); steps
   with too few points are treated as noise;
3. **rejects spikes**: boundary points that stick out from the median of their
   neighbours;
4. **traces the connected boundary**: walks forward choosing the shortest,
   smoothest on-sheet step, starts a new run at any gap larger than
   `maximum_gap`, and keeps the longest run, which drops other objects and
   background;
5. **projects** the traced points onto the sheet and **resamples** them at the
   requested point spacing;
6. **reverses every second pass**, so the tool moves left to right, then right
   to left, instead of travelling back to the start of each row.

Around the slicer:

- **Preparation** (`cloud.py`): crop to a working area (on a depth camera the z
  limits are the depth range) and voxel downsampling to set the point density.
- **Surface normals** (`normals.py`): principal component analysis of the
  neighbours within a radius; the normal is the eigenvector with the smallest
  eigenvalue (3x3 Jacobi solver), flipped to face the camera.
- **Poses and export** (`poses.py`): position + normal per point, written as
  CSV, JSON, or a plain text program of `LIN` moves with `TOOL ON` / `TOOL OFF`
  around each pass. The tool approach direction is the reversed normal.

### Coverage settings

| Setting | CLI option | Meaning |
| --- | --- | --- |
| Working area | `--crop-x/y/z MIN MAX` | Part of the scan to cover |
| Point density | `--voxel` | Voxel size for downsampling |
| Slicing direction | `--slicing-axis`, `--travel-axis` | Which way the passes run |
| Pass spacing | `--pass-spacing` | Distance between neighbouring passes |
| Path density | `--point-spacing` | Distance between poses along a pass |
| Connectivity | `--max-gap` | Largest step that still counts as the same surface |

## Run it

Python 3.10 or newer. No third-party packages are needed for the planner or
the tests.

```bash
git clone https://github.com/andresgaona7/point-cloud-path-planner.git
cd point-cloud-path-planner

# Built-in synthetic panel: a curved, wavy surface with sensor noise and stray points
PYTHONPATH=src python3 -m pcpath

# The same scan from a file, cropped, downsampled, and exported
PYTHONPATH=src python3 -m pcpath examples/data/demo_panel.xyz \
    --crop-z 0 0.5 --voxel 0.01 \
    --csv poses.csv --program program.txt
```

Example output:

```text
input:        synthetic panel (5850 points, 5850 after cropping/downsampling)
passes:       10
poses:        318
time:         0.03 s
first pose:   (-0.575, -0.359, 0.151) normal (-0.23, -0.02, 0.97)
last pose:    (-0.600, 0.361, 0.203) normal (-0.27, -0.05, 0.96)
```

Your own scans can be ASCII PLY files or XYZ/CSV text files (one `x y z` per
line). Use `--viewpoint X Y Z` to give the camera position in the cloud's
frame, so the normals face the right side; for a cloud in the camera's own
frame use `--viewpoint 0 0 0`, and pick `--surface-axis` and `--surface-side`
so they point from the part towards the camera.

To see the path in 3D (needs `pip install matplotlib`):

```bash
PYTHONPATH=src python3 examples/plot_path.py
```

You can also install the package (`pip install -e .`) and run `pcpath`.

## Tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

The tests cover the slicer steps one by one (boundary side, sparse-step and
spike rejection, gap handling in the trace, resampling), the full pipeline on a
flat plate and on the noisy demo panel (the path must stay within 1 cm of the
true surface), the eigen solver, normals on a tilted plane, file input and the
exported program. They also run in GitHub Actions on Linux and macOS.

## What was left out

The original prototype also captured live data from the depth camera,
calibrated the camera to the robot with a checkerboard, transformed the poses
into the robot-base frame, checked them in a robot simulator, and sent them
over TCP/IP to a separate motion-control application. Those parts depended on
specific hardware and proprietary software, so they are not included; the
poses are exported to files instead. The interactive operator interface is
also not included.

## Limitations

This is a demonstration of the path-planning idea, not production software.
It assumes a surface that is roughly a height field along the chosen surface
axis, and it does no collision, reachability or singularity checking. Do not
send its output to a physical robot without those checks, calibration and
task-specific safety controls.

## License

MIT, see [LICENSE](LICENSE).
