"""Generate surface-following tool paths from a 3D point cloud."""

from .cloud import WorkingArea, clean, crop, load_points, voxel_downsample
from .normals import estimate_normals
from .poses import Pose, passes_to_poses, to_program, write_csv, write_json, write_program
from .slicer import SlicerConfig, generate_passes
from .synthetic import make_demo_cloud

__all__ = [
    "Pose",
    "SlicerConfig",
    "WorkingArea",
    "clean",
    "crop",
    "estimate_normals",
    "generate_passes",
    "load_points",
    "make_demo_cloud",
    "passes_to_poses",
    "to_program",
    "voxel_downsample",
    "write_csv",
    "write_json",
    "write_program",
]

__version__ = "0.1.0"
