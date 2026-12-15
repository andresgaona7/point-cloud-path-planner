"""Command line: ``python -m pcpath [cloud.xyz|cloud.ply] [options]``.

Without an input file the built-in synthetic panel is used.
"""

from __future__ import annotations

import argparse
import sys
import time

from .cloud import WorkingArea, crop, load_points, voxel_downsample
from .poses import passes_to_poses, write_csv, write_json, write_program
from .slicer import AXIS_NAMES, SlicerConfig, generate_passes
from .synthetic import make_demo_cloud


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m pcpath",
        description="Generate back-and-forth tool paths over a scanned surface.",
    )
    parser.add_argument("input", nargs="?", help="ASCII PLY or XYZ/CSV point cloud (default: synthetic panel)")

    area = parser.add_argument_group("working area and density")
    for axis in "xyz":
        area.add_argument(f"--crop-{axis}", nargs=2, type=float, metavar=("MIN", "MAX"), help=f"keep points with {axis} in [MIN, MAX]")
    area.add_argument("--voxel", type=float, default=0.0, help="voxel size for downsampling; 0 disables (default)")

    slicing = parser.add_argument_group("slicing")
    slicing.add_argument("--slicing-axis", choices="xyz", default="y", help="normal of the slicing sheet (default y)")
    slicing.add_argument("--travel-axis", choices="xyz", default="x", help="direction along each pass (default x)")
    slicing.add_argument("--surface-axis", choices="xyz", default="z", help="axis pointing between part and tool (default z)")
    slicing.add_argument("--surface-side", choices=("max", "min"), default="max", help="tool side of the part along the surface axis (default max)")
    slicing.add_argument("--pass-spacing", type=float, default=0.08)
    slicing.add_argument("--band", type=float, default=0.025, help="half width of the slicing band")
    slicing.add_argument("--point-spacing", type=float, default=0.04)
    slicing.add_argument("--max-gap", type=float, default=0.12, help="largest step that still counts as connected")

    normals = parser.add_argument_group("normals")
    normals.add_argument("--normal-radius", type=float, default=0.05)
    normals.add_argument("--viewpoint", nargs=3, type=float, default=(0.0, 0.0, 1.0), metavar=("X", "Y", "Z"), help="camera position used to orient normals (default 0 0 1)")

    output = parser.add_argument_group("output")
    output.add_argument("--csv", help="write poses to this CSV file")
    output.add_argument("--json", help="write poses to this JSON file")
    output.add_argument("--program", help="write a plain text motion program")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    started = time.perf_counter()

    cloud = load_points(args.input) if args.input else make_demo_cloud()
    source = args.input or "synthetic panel"
    loaded = len(cloud)

    area = WorkingArea(
        x=tuple(args.crop_x) if args.crop_x else None,
        y=tuple(args.crop_y) if args.crop_y else None,
        z=tuple(args.crop_z) if args.crop_z else None,
    )
    cloud = crop(cloud, area)
    if args.voxel > 0:
        cloud = voxel_downsample(cloud, args.voxel)
    if not cloud:
        print("no points left after cropping", file=sys.stderr)
        return 1

    config = SlicerConfig(
        slicing_axis=AXIS_NAMES[args.slicing_axis],
        travel_axis=AXIS_NAMES[args.travel_axis],
        surface_axis=AXIS_NAMES[args.surface_axis],
        surface_side=args.surface_side,
        pass_spacing=args.pass_spacing,
        band_half_width=args.band,
        point_spacing=args.point_spacing,
        maximum_gap=args.max_gap,
    )
    passes = generate_passes(cloud, config)
    poses = passes_to_poses(passes, cloud, args.normal_radius, tuple(args.viewpoint))
    elapsed = time.perf_counter() - started

    print(f"input:        {source} ({loaded} points, {len(cloud)} after cropping/downsampling)")
    print(f"passes:       {len(passes)}")
    print(f"poses:        {len(poses)}")
    print(f"time:         {elapsed:.2f} s")
    if poses:
        first, last = poses[0], poses[-1]
        print(f"first pose:   ({first.x:.3f}, {first.y:.3f}, {first.z:.3f}) normal ({first.nx:.2f}, {first.ny:.2f}, {first.nz:.2f})")
        print(f"last pose:    ({last.x:.3f}, {last.y:.3f}, {last.z:.3f}) normal ({last.nx:.2f}, {last.ny:.2f}, {last.nz:.2f})")

    for path, writer in ((args.csv, write_csv), (args.json, write_json), (args.program, write_program)):
        if path:
            writer(poses, path)
            print(f"wrote:        {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
