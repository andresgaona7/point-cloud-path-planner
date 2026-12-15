"""Synthetic scans, so the planner runs without a camera."""

from __future__ import annotations

import math
import random

from .cloud import Point


def surface_height(x: float, y: float) -> float:
    """Height of the demo part: a gently curved, slightly wavy panel."""
    return 0.18 + 0.08 * math.cos(2.8 * x) + 0.03 * math.sin(4.0 * y)


def make_demo_cloud(
    seed: int = 7,
    noise: float = 0.002,
    outliers: int = 450,
    columns: int = 90,
    rows: int = 60,
) -> list[Point]:
    """A curved panel seen from above, with sensor noise and stray points.

    The panel spans x in [-0.6, 0.6] and y in [-0.4, 0.4] metres; z is up,
    towards the camera. The stray points imitate background and noise that a
    real depth camera records around the part.
    """
    rng = random.Random(seed)
    cloud: list[Point] = []
    for row in range(rows):
        y = -0.4 + 0.8 * row / (rows - 1)
        for column in range(columns):
            x = -0.6 + 1.2 * column / (columns - 1)
            cloud.append(
                (
                    x + rng.gauss(0.0, noise),
                    y + rng.gauss(0.0, noise),
                    surface_height(x, y) + rng.gauss(0.0, noise),
                )
            )
    for _ in range(outliers):
        cloud.append(
            (rng.uniform(-1.4, 1.4), rng.uniform(-0.8, 0.8), rng.uniform(-0.2, 0.7))
        )
    return cloud


def write_xyz(points: list[Point], path: str) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("# x y z (metres)\n")
        for point in points:
            handle.write(f"{point[0]:.6f} {point[1]:.6f} {point[2]:.6f}\n")
