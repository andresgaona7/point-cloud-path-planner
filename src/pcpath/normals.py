"""Surface normals by principal component analysis of local neighbourhoods.

For each query point, the neighbours within a radius are collected and their
3x3 covariance matrix is computed. The eigenvector with the smallest eigenvalue
is the direction in which the surface varies least: the surface normal. The
normal is then flipped to face the viewpoint (the camera), because PCA alone
cannot tell the two sides of a surface apart.
"""

from __future__ import annotations

import math
from typing import Sequence

from .cloud import NeighbourGrid, Point, Vector

Matrix = list[list[float]]


def symmetric_eigen(matrix: Sequence[Sequence[float]]) -> tuple[list[float], Matrix]:
    """Eigen-decompose a symmetric 3x3 matrix with cyclic Jacobi rotations.

    Returns ``(eigenvalues, eigenvectors)`` sorted by ascending eigenvalue;
    ``eigenvectors[k]`` is the unit vector for ``eigenvalues[k]``.
    """
    a = [list(map(float, row)) for row in matrix]
    v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    for _ in range(50):
        off = a[0][1] ** 2 + a[0][2] ** 2 + a[1][2] ** 2
        if off < 1e-30:
            break
        for p, q in ((0, 1), (0, 2), (1, 2)):
            if abs(a[p][q]) < 1e-300:
                continue
            theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q])
            t = math.copysign(1.0, theta) / (abs(theta) + math.sqrt(theta * theta + 1.0))
            c = 1.0 / math.sqrt(t * t + 1.0)
            s = t * c
            for k in range(3):
                akp, akq = a[k][p], a[k][q]
                a[k][p] = c * akp - s * akq
                a[k][q] = s * akp + c * akq
            for k in range(3):
                apk, aqk = a[p][k], a[q][k]
                a[p][k] = c * apk - s * aqk
                a[q][k] = s * apk + c * aqk
            for k in range(3):
                vkp, vkq = v[k][p], v[k][q]
                v[k][p] = c * vkp - s * vkq
                v[k][q] = s * vkp + c * vkq
    order = sorted(range(3), key=lambda k: a[k][k])
    values = [a[k][k] for k in order]
    vectors = [[v[0][k], v[1][k], v[2][k]] for k in order]
    return values, vectors


def covariance(points: Sequence[Point]) -> Matrix:
    count = len(points)
    mean = [sum(point[axis] for point in points) / count for axis in range(3)]
    result = [[0.0] * 3 for _ in range(3)]
    for point in points:
        delta = [point[axis] - mean[axis] for axis in range(3)]
        for row in range(3):
            for column in range(3):
                result[row][column] += delta[row] * delta[column]
    return [[value / count for value in row] for row in result]


def estimate_normal(
    neighbours: Sequence[Point],
    at: Point,
    viewpoint: Vector,
) -> Vector:
    """Unit normal of the patch ``neighbours`` around ``at``, facing ``viewpoint``."""
    if len(neighbours) < 3:
        raise ValueError("at least three neighbours are needed for a normal")
    _, vectors = symmetric_eigen(covariance(neighbours))
    normal = vectors[0]
    length = math.sqrt(sum(value * value for value in normal))
    normal = [value / length for value in normal]
    to_view = [viewpoint[axis] - at[axis] for axis in range(3)]
    if sum(normal[axis] * to_view[axis] for axis in range(3)) < 0:
        normal = [-value for value in normal]
    return (normal[0], normal[1], normal[2])


def estimate_normals(
    queries: Sequence[Point],
    cloud: Sequence[Point] | NeighbourGrid,
    radius: float,
    viewpoint: Vector = (0.0, 0.0, 0.0),
) -> list[Vector]:
    """Estimate a normal at each query point from the surrounding ``cloud``.

    ``viewpoint`` is the camera position in the cloud's frame. A depth camera's
    own frame has the camera at the origin, which is the default.
    """
    grid = cloud if isinstance(cloud, NeighbourGrid) else NeighbourGrid(cloud, radius)
    normals = []
    for point in queries:
        neighbours = grid.within(point, radius)
        normals.append(estimate_normal(neighbours, point, viewpoint))
    return normals
