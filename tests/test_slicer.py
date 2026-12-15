import math
import unittest

from pcpath.slicer import (
    SlicerConfig,
    generate_passes,
    reject_spikes,
    resample,
    surface_boundary,
    trace_boundary,
)
from pcpath.synthetic import make_demo_cloud, surface_height


def flat_grid(z=0.0, step=0.01, x_range=(0.0, 1.0), y_range=(0.0, 0.5)):
    points = []
    nx = round((x_range[1] - x_range[0]) / step) + 1
    ny = round((y_range[1] - y_range[0]) / step) + 1
    for i in range(nx):
        for j in range(ny):
            points.append((x_range[0] + i * step, y_range[0] + j * step, z))
    return points


class ConfigTests(unittest.TestCase):
    def test_axes_must_differ(self):
        with self.assertRaises(ValueError):
            SlicerConfig(slicing_axis=0, travel_axis=0, surface_axis=2)

    def test_distances_must_be_positive(self):
        with self.assertRaises(ValueError):
            SlicerConfig(pass_spacing=0)


class PassTests(unittest.TestCase):
    def test_flat_plate_gives_evenly_spaced_alternating_passes(self):
        config = SlicerConfig(pass_spacing=0.1, band_half_width=0.02, point_spacing=0.05, edge_trim=0.0)
        passes = generate_passes(flat_grid(), config)

        self.assertGreaterEqual(len(passes), 4)
        ys = [path[0][1] for path in passes]
        for a, b in zip(ys, ys[1:]):
            self.assertAlmostEqual(b - a, 0.1, places=9)
        for index, path in enumerate(passes):
            xs = [point[0] for point in path]
            if index % 2 == 0:
                self.assertEqual(xs, sorted(xs))
            else:
                self.assertEqual(xs, sorted(xs, reverse=True))
            self.assertTrue(all(abs(point[1] - path[0][1]) < 1e-12 for point in path), "pass is planar")
            self.assertTrue(all(point[2] == 0.0 for point in path))

    def test_consecutive_passes_end_and_start_on_the_same_side(self):
        passes = generate_passes(flat_grid(), SlicerConfig(pass_spacing=0.1, edge_trim=0.0))
        for previous, following in zip(passes, passes[1:]):
            self.assertLess(abs(previous[-1][0] - following[0][0]), 0.05)

    def test_slicing_direction_can_be_swapped(self):
        config = SlicerConfig(slicing_axis=0, travel_axis=1, pass_spacing=0.2, edge_trim=0.0)
        passes = generate_passes(flat_grid(), config)
        for path in passes:
            self.assertTrue(all(abs(point[0] - path[0][0]) < 1e-12 for point in path))

    def test_demo_path_stays_on_the_surface_despite_outliers(self):
        cloud = make_demo_cloud()
        passes = generate_passes(cloud)
        self.assertEqual(len(passes), 10)
        for path in passes:
            for x, y, z in path:
                self.assertLess(abs(z - surface_height(x, y)), 0.01)
            span = max(p[0] for p in path) - min(p[0] for p in path)
            self.assertGreater(span, 1.0, "each pass covers most of the 1.2 m panel")

    def test_empty_and_invalid_points_are_ignored(self):
        self.assertEqual(generate_passes([]), [])
        self.assertEqual(generate_passes([(math.nan, 0.0, 0.0)]), [])


class StepTests(unittest.TestCase):
    config = SlicerConfig(boundary_step=0.1, maximum_gap=0.15, min_bin_points=1)

    def test_boundary_takes_the_tool_side(self):
        band = [(0.05, 0.0, z) for z in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)]
        (point,) = surface_boundary(band, self.config)
        self.assertAlmostEqual(point[2], 0.9)  # 90th percentile, not the top outlier
        low = surface_boundary(band, SlicerConfig(boundary_step=0.1, surface_side="min", min_bin_points=1))
        self.assertAlmostEqual(low[0][2], 0.1)

    def test_sparse_bins_are_dropped(self):
        band = [(0.05, 0.0, 0.0)] * 3 + [(0.55, 0.0, 0.0)]
        boundary = surface_boundary(band, SlicerConfig(boundary_step=0.1, min_bin_points=3))
        self.assertEqual(len(boundary), 1)

    def test_spike_is_rejected(self):
        line = [(0.1 * i, 0.0, 0.0) for i in range(7)]
        line[3] = (0.3, 0.0, 0.5)
        kept = reject_spikes(line, self.config)
        self.assertEqual(len(kept), 6)
        self.assertNotIn((0.3, 0.0, 0.5), kept)

    def test_trace_keeps_the_longest_connected_run(self):
        main = [(0.1 * i, 0.0, 0.0) for i in range(6)]
        island = [(1.5, 0.0, 0.0), (1.6, 0.0, 0.0)]
        self.assertEqual(trace_boundary(main + island, 0.0, self.config), main)

    def test_trace_skips_a_point_that_jumps_off_the_surface(self):
        boundary = [(0.0, 0.0, 0.0), (0.05, 0.0, 0.12), (0.1, 0.0, 0.0), (0.2, 0.0, 0.0)]
        traced = trace_boundary(boundary, 0.0, self.config)
        self.assertEqual(traced, [(0.0, 0.0, 0.0), (0.1, 0.0, 0.0), (0.2, 0.0, 0.0)])

    def test_resample_spacing_and_end_points(self):
        polyline = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0)]
        points = resample(polyline, 0.25)
        self.assertEqual(points[0], polyline[0])
        self.assertEqual(points[-1], polyline[-1])
        self.assertEqual(len(points), 9)
        for a, b in zip(points, points[1:]):
            self.assertAlmostEqual(math.dist(a, b), 0.25)


if __name__ == "__main__":
    unittest.main()
