"""Target poses (position + tool direction) and file export.

A pose is a path point plus the direction the tool should face. The tool
points *into* the surface, so its approach direction is the reversed surface
normal. Poses are exported to CSV or JSON, or to a plain text motion program
with linear moves and tool on/off lines that a robot-side program can parse.
Sending poses to a robot is out of scope for this repository.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import csv
import json
from pathlib import Path
from typing import Sequence

from .cloud import NeighbourGrid, Point, Vector
from .normals import estimate_normals


@dataclass(frozen=True)
class Pose:
    pass_index: int
    x: float
    y: float
    z: float
    nx: float
    ny: float
    nz: float

    @property
    def position(self) -> Point:
        return (self.x, self.y, self.z)

    @property
    def normal(self) -> Vector:
        return (self.nx, self.ny, self.nz)

    @property
    def approach(self) -> Vector:
        """Tool direction: towards the surface, opposite to the normal."""
        return (-self.nx, -self.ny, -self.nz)


def passes_to_poses(
    passes: Sequence[Sequence[Point]],
    cloud: Sequence[Point],
    normal_radius: float,
    viewpoint: Vector,
) -> list[Pose]:
    """Attach a surface normal, estimated from ``cloud``, to every path point."""
    grid = NeighbourGrid(cloud, normal_radius)
    poses = []
    for index, path in enumerate(passes):
        for point, normal in zip(path, estimate_normals(path, grid, normal_radius, viewpoint)):
            poses.append(Pose(index, *point, *normal))
    return poses


FIELDS = ["pass_index", "x", "y", "z", "nx", "ny", "nz"]


def write_csv(poses: Sequence[Pose], path: str | Path) -> None:
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for pose in poses:
            writer.writerow(asdict(pose))


def write_json(poses: Sequence[Pose], path: str | Path) -> None:
    Path(path).write_text(
        json.dumps([asdict(pose) for pose in poses], indent=2) + "\n", encoding="utf-8"
    )


def to_program(poses: Sequence[Pose], precision: int = 5) -> str:
    """Plain text motion program.

    Format, one command per line::

        TOOL OFF
        LIN x y z ax ay az      # linear move; (ax, ay, az) = tool approach
        TOOL ON                 # after reaching the first point of a pass
        ...
        TOOL OFF                # at the end of each pass

    The tool is switched off between passes so that the move from the end of
    one pass to the start of the next does not paint or record.
    """
    lines = ["TOOL OFF"]
    current_pass = None
    for pose in poses:
        if pose.pass_index != current_pass:
            if current_pass is not None:
                lines.append("TOOL OFF")
        values = (*pose.position, *pose.approach)
        # "+ 0.0" turns -0.0 into 0.0 so the program text stays clean.
        lines.append("LIN " + " ".join(f"{value + 0.0:.{precision}f}" for value in values))
        if pose.pass_index != current_pass:
            lines.append("TOOL ON")
            current_pass = pose.pass_index
    lines.append("TOOL OFF")
    return "\n".join(lines) + "\n"


def write_program(poses: Sequence[Pose], path: str | Path) -> None:
    Path(path).write_text(to_program(poses), encoding="utf-8")
