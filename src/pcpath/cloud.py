"""Point-cloud preparation: validation, cropping, downsampling and file input.

Everything here uses plain Python so the planner runs without PCL, NumPy or a
camera. Points are ``(x, y, z)`` tuples in metres.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Iterable, Optional, Sequence

Point = tuple[float, float, float]
Vector = tuple[float, float, float]


def clean(points: Iterable[Sequence[float]]) -> list[Point]:
    """Convert to float tuples and drop points with NaN or infinite values.

    Depth cameras report missing measurements as NaN or zero depth; dropping
    them early keeps every later step simple.
    """
    cloud: list[Point] = []
    for point in points:
        if len(point) != 3:
            raise ValueError("each point must contain x, y and z")
        converted = (float(point[0]), float(point[1]), float(point[2]))
        if all(math.isfinite(value) for value in converted):
            cloud.append(converted)
    return cloud


@dataclass(frozen=True)
class WorkingArea:
    """Axis-aligned box that keeps only the part of the scan to be covered.

    Each limit is ``(minimum, maximum)`` or ``None`` for no limit on that axis.
    On a depth camera the z limits are the depth range.
    """

    x: Optional[tuple[float, float]] = None
    y: Optional[tuple[float, float]] = None
    z: Optional[tuple[float, float]] = None

    def contains(self, point: Point) -> bool:
        for value, limits in zip(point, (self.x, self.y, self.z)):
            if limits is not None and not (limits[0] <= value <= limits[1]):
                return False
        return True


def crop(points: Iterable[Point], area: WorkingArea) -> list[Point]:
    """Keep the points inside ``area``."""
    return [point for point in points if area.contains(point)]


def voxel_downsample(points: Iterable[Point], voxel_size: float) -> list[Point]:
    """Replace all points that share a cubic voxel with their centroid.

    This sets the point density used by the planner: a larger voxel gives a
    lighter cloud and a faster, coarser result.
    """
    if voxel_size <= 0:
        raise ValueError("voxel_size must be positive")
    sums: dict[tuple[int, int, int], list[float]] = {}
    for x, y, z in points:
        key = (
            math.floor(x / voxel_size),
            math.floor(y / voxel_size),
            math.floor(z / voxel_size),
        )
        total = sums.setdefault(key, [0.0, 0.0, 0.0, 0.0])
        total[0] += x
        total[1] += y
        total[2] += z
        total[3] += 1.0
    return [
        (total[0] / total[3], total[1] / total[3], total[2] / total[3])
        for _, total in sorted(sums.items())
    ]


class NeighbourGrid:
    """Uniform hash grid for fixed-radius neighbour queries.

    A small stand-in for the k-d tree a point-cloud library would use.
    """

    def __init__(self, points: Sequence[Point], cell_size: float) -> None:
        if cell_size <= 0:
            raise ValueError("cell_size must be positive")
        self.points = list(points)
        self.cell_size = cell_size
        self._cells: dict[tuple[int, int, int], list[int]] = {}
        for index, point in enumerate(self.points):
            self._cells.setdefault(self._key(point), []).append(index)

    def _key(self, point: Sequence[float]) -> tuple[int, int, int]:
        return (
            math.floor(point[0] / self.cell_size),
            math.floor(point[1] / self.cell_size),
            math.floor(point[2] / self.cell_size),
        )

    def within(self, centre: Sequence[float], radius: float) -> list[Point]:
        """Return all points no further than ``radius`` from ``centre``."""
        reach = math.ceil(radius / self.cell_size)
        cx, cy, cz = self._key(centre)
        radius_sq = radius * radius
        found: list[Point] = []
        for dx in range(-reach, reach + 1):
            for dy in range(-reach, reach + 1):
                for dz in range(-reach, reach + 1):
                    for index in self._cells.get((cx + dx, cy + dy, cz + dz), ()):
                        point = self.points[index]
                        if (
                            (point[0] - centre[0]) ** 2
                            + (point[1] - centre[1]) ** 2
                            + (point[2] - centre[2]) ** 2
                        ) <= radius_sq:
                            found.append(point)
        return found


def load_points(path: str | Path) -> list[Point]:
    """Read a point cloud from an ASCII PLY file or an XYZ/CSV text file.

    XYZ/CSV files hold one point per line; the first three numbers are used,
    separated by spaces, tabs or commas. Lines that do not start with a number
    (headers, comments) are skipped.
    """
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        lines = handle.read().splitlines()

    if lines and lines[0].strip() == "ply":
        return _parse_ascii_ply(lines)

    points: list[list[float]] = []
    for line in lines:
        fields = line.replace(",", " ").split()
        if len(fields) < 3:
            continue
        try:
            points.append([float(value) for value in fields[:3]])
        except ValueError:
            continue
    return clean(points)


def _parse_ascii_ply(lines: list[str]) -> list[Point]:
    vertex_count = 0
    properties: list[str] = []
    in_vertex = False
    body_start = None
    for index, line in enumerate(lines):
        fields = line.split()
        if not fields:
            continue
        if fields[0] == "format" and fields[1] != "ascii":
            raise ValueError("only ASCII PLY files are supported")
        if fields[0] == "element":
            in_vertex = fields[1] == "vertex"
            if in_vertex:
                vertex_count = int(fields[2])
        elif fields[0] == "property" and in_vertex:
            properties.append(fields[-1])
        elif fields[0] == "end_header":
            body_start = index + 1
            break
    if body_start is None:
        raise ValueError("PLY header has no end_header line")
    try:
        columns = [properties.index(name) for name in ("x", "y", "z")]
    except ValueError as error:
        raise ValueError("PLY vertices need x, y and z properties") from error

    points = []
    for line in lines[body_start : body_start + vertex_count]:
        fields = line.split()
        points.append([float(fields[column]) for column in columns])
    return clean(points)
