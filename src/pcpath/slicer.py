"""The slicer: turn a measured surface into ordered, back-and-forth passes.

Picture a flat sheet moved through the scan at a fixed spacing. For each sheet
position the slicer

1. selects the points inside a narrow band around the sheet,
2. keeps the visible surface boundary of that band (one point per small step
   along the travel direction, taken from the side facing the tool),
3. rejects isolated spikes that stick out of the boundary,
4. traces the connected boundary points in order and drops anything that is
   separated by a gap (another object, background, noise),
5. projects the traced points onto the sheet, so each pass is planar,
6. resamples the traced boundary at the requested point spacing, and
7. reverses every second pass so the tool moves back and forth instead of
   returning to the same side after each row.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Sequence

from .cloud import Point, clean

AXIS_NAMES = {"x": 0, "y": 1, "z": 2}


@dataclass(frozen=True)
class SlicerConfig:
    """Coverage settings.

    ``slicing_axis`` is the normal of the slicing sheet (the direction in which
    passes are stacked), ``travel_axis`` is the direction of motion along a
    pass, and ``surface_axis`` points from the part towards (``"max"``) or away
    from (``"min"``) the tool. The three axes must be different.
    Distances are in the cloud's units (metres for a depth camera).
    """

    slicing_axis: int = 1
    travel_axis: int = 0
    surface_axis: int = 2
    surface_side: str = "max"
    pass_spacing: float = 0.08
    band_half_width: float = 0.025
    boundary_step: float = 0.02
    point_spacing: float = 0.04
    maximum_gap: float = 0.12
    min_bin_points: int = 3
    spike_tolerance: float = 0.01
    edge_trim: float = 0.05

    def __post_init__(self) -> None:
        if {self.slicing_axis, self.travel_axis, self.surface_axis} != {0, 1, 2}:
            raise ValueError("slicing, travel and surface axes must be different")
        if self.surface_side not in {"min", "max"}:
            raise ValueError("surface_side must be 'min' or 'max'")
        distances = (
            self.pass_spacing,
            self.band_half_width,
            self.boundary_step,
            self.point_spacing,
            self.maximum_gap,
            self.spike_tolerance,
        )
        if min(distances) <= 0:
            raise ValueError("all distance settings must be positive")
        if self.min_bin_points < 1:
            raise ValueError("min_bin_points must be at least 1")
        if not 0 <= self.edge_trim < 0.5:
            raise ValueError("edge_trim must be in [0, 0.5)")


def slice_band(
    cloud: Sequence[Point], plane_position: float, config: SlicerConfig
) -> list[Point]:
    """Points within ``band_half_width`` of the slicing sheet."""
    axis = config.slicing_axis
    return [
        point
        for point in cloud
        if abs(point[axis] - plane_position) <= config.band_half_width
    ]


def surface_boundary(band: Sequence[Point], config: SlicerConfig) -> list[Point]:
    """Keep one visible-surface point per ``boundary_step`` along the travel axis.

    Within each step, the point at the 90th percentile towards the tool is
    used rather than the extreme one, so a single noisy point does not pull the
    path off the surface. Steps with fewer than ``min_bin_points`` points are
    treated as noise and skipped: a real surface fills every step densely.
    """
    if not band:
        return []
    travel, surface = config.travel_axis, config.surface_axis
    origin = min(point[travel] for point in band)
    bins: dict[int, list[Point]] = {}
    for point in band:
        bins.setdefault(math.floor((point[travel] - origin) / config.boundary_step), []).append(point)

    fraction = 0.9 if config.surface_side == "max" else 0.1
    boundary = []
    for _, members in sorted(bins.items()):
        if len(members) < config.min_bin_points:
            continue
        ordered = sorted(members, key=lambda point: point[surface])
        boundary.append(ordered[round(fraction * (len(ordered) - 1))])
    return boundary


def reject_spikes(boundary: Sequence[Point], config: SlicerConfig) -> list[Point]:
    """Drop boundary points that stick out from their neighbours.

    Each point is compared with the median surface coordinate of a window of
    five consecutive boundary points centred on it. On a smooth surface the
    median follows the shape, so only isolated spikes (stray points above or
    below the part) differ by more than ``spike_tolerance``.
    """
    surface = config.surface_axis
    if len(boundary) < 3:
        return list(boundary)
    kept = []
    for index, point in enumerate(boundary):
        window = boundary[max(0, index - 2) : index + 3]
        heights = sorted(member[surface] for member in window)
        median = heights[len(heights) // 2]
        if abs(point[surface] - median) <= config.spike_tolerance:
            kept.append(point)
    return kept


def trace_boundary(
    boundary: Sequence[Point], plane_position: float, config: SlicerConfig
) -> list[Point]:
    """Walk the boundary in the travel direction and keep its longest connected run.

    From the current point the walk steps to the point ahead that minimises
    *step length in the travel/surface plane + distance from the slicing
    sheet*, which favours short, smooth, on-plane steps and skips points that
    jump away from the surface. A step longer than ``maximum_gap``
    closes the current run and starts a new one. The longest run is returned.
    """
    travel, slicing, surface = config.travel_axis, config.slicing_axis, config.surface_axis
    remaining = sorted(boundary, key=lambda point: point[travel])
    if len(remaining) < 2:
        return list(remaining)

    runs: list[list[Point]] = [[remaining[0]]]
    index = 0
    while index < len(remaining) - 1:
        current = remaining[index]
        best_index, best_score = None, math.inf
        for candidate_index in range(index + 1, len(remaining)):
            candidate = remaining[candidate_index]
            ahead = candidate[travel] - current[travel]
            if ahead >= best_score:
                break  # sorted by travel: no later candidate can score lower
            step = math.hypot(ahead, candidate[surface] - current[surface])
            score = step + abs(candidate[slicing] - plane_position)
            if score < best_score:
                best_index, best_score = candidate_index, score
        assert best_index is not None
        nxt = remaining[best_index]
        if math.dist(current, nxt) > config.maximum_gap:
            runs.append([])
        runs[-1].append(nxt)
        index = best_index
    return max(runs, key=len)


def project_to_plane(points: Sequence[Point], plane_position: float, config: SlicerConfig) -> list[Point]:
    """Move each point onto the slicing sheet along the slicing axis."""
    axis = config.slicing_axis
    projected = []
    for point in points:
        moved = list(point)
        moved[axis] = plane_position
        projected.append((moved[0], moved[1], moved[2]))
    return projected


def resample(polyline: Sequence[Point], spacing: float) -> list[Point]:
    """Points every ``spacing`` along the polyline, keeping both end points."""
    if len(polyline) < 2:
        return list(polyline)
    result = [polyline[0]]
    carried = 0.0
    for start, end in zip(polyline, polyline[1:]):
        length = math.dist(start, end)
        if length == 0:
            continue
        distance = spacing - carried
        while distance <= length + 1e-12:
            t = distance / length
            result.append(tuple(s + t * (e - s) for s, e in zip(start, end)))  # type: ignore[arg-type]
            distance += spacing
        carried = length - (distance - spacing)
    if math.dist(result[-1], polyline[-1]) > 1e-9:
        result.append(polyline[-1])
    return result


def plane_positions(cloud: Sequence[Point], config: SlicerConfig) -> list[float]:
    """Sheet positions, ``pass_spacing`` apart, across the trimmed extent of the cloud.

    ``edge_trim`` ignores that fraction of points at each end of the slicing
    axis, so a few stray points do not add empty passes.
    """
    values = sorted(point[config.slicing_axis] for point in cloud)
    low = values[round(config.edge_trim * (len(values) - 1))] + config.band_half_width
    high = values[round((1 - config.edge_trim) * (len(values) - 1))] - config.band_half_width
    positions = []
    position = low
    while position <= high + config.pass_spacing / 2:
        positions.append(position)
        position += config.pass_spacing
    return positions


def generate_passes(
    points: Iterable[Sequence[float]], config: SlicerConfig = SlicerConfig()
) -> list[list[Point]]:
    """Run the full slicer and return the ordered passes.

    Passes with fewer than two points are skipped. Every second output pass
    is reversed, so consecutive passes always run in opposite directions.
    """
    cloud = clean(points)
    if not cloud:
        return []
    passes: list[list[Point]] = []
    for position in plane_positions(cloud, config):
        band = slice_band(cloud, position, config)
        boundary = reject_spikes(surface_boundary(band, config), config)
        traced = trace_boundary(boundary, position, config)
        path = resample(project_to_plane(traced, position, config), config.point_spacing)
        if len(path) < 2:
            continue
        if len(passes) % 2 == 1:
            path.reverse()
        passes.append(path)
    return passes
