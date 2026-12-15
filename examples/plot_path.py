"""Plot the synthetic scan and the generated path in 3D.

Requires matplotlib (``pip install matplotlib``). Run from the repository root:

    PYTHONPATH=src python examples/plot_path.py [--save path.png]
"""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt

from pcpath import SlicerConfig, generate_passes, make_demo_cloud, passes_to_poses


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", help="save the figure instead of opening a window")
    args = parser.parse_args()

    cloud = make_demo_cloud()
    passes = generate_passes(cloud, SlicerConfig())
    poses = passes_to_poses(passes, cloud, normal_radius=0.05, viewpoint=(0.0, 0.0, 1.0))

    figure = plt.figure(figsize=(9, 6))
    axes = figure.add_subplot(projection="3d")
    xs, ys, zs = zip(*cloud)
    axes.scatter(xs, ys, zs, s=1, c="0.75", label="scan")

    path = [pose.position for pose in poses]
    px, py, pz = zip(*path)
    axes.plot(px, py, pz, color="tab:green", linewidth=1.5, label="tool path")
    axes.quiver(
        px, py, pz,
        [pose.nx for pose in poses], [pose.ny for pose in poses], [pose.nz for pose in poses],
        length=0.04, color="tab:blue", linewidth=0.6, label="normals",
    )
    axes.set_xlabel("x [m]")
    axes.set_ylabel("y [m]")
    axes.set_zlabel("z [m]")
    axes.set_zlim(-0.2, 0.7)
    axes.legend(loc="upper left")
    axes.set_title(f"{len(passes)} passes, {len(poses)} poses")

    if args.save:
        figure.savefig(args.save, dpi=150, bbox_inches="tight")
    else:
        plt.show()


if __name__ == "__main__":
    main()
