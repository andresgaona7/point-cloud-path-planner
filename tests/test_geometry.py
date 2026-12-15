import math
import random
import tempfile
import unittest
from pathlib import Path

from pcpath.cloud import WorkingArea, crop, load_points, voxel_downsample
from pcpath.normals import estimate_normals, symmetric_eigen
from pcpath.poses import Pose, passes_to_poses, to_program, write_csv, write_json
from pcpath.synthetic import make_demo_cloud


class EigenTests(unittest.TestCase):
    def test_diagonal_matrix(self):
        values, vectors = symmetric_eigen([[3, 0, 0], [0, 1, 0], [0, 0, 2]])
        self.assertEqual([round(v, 12) for v in values], [1, 2, 3])
        self.assertAlmostEqual(abs(vectors[0][1]), 1.0)

    def test_reconstructs_random_symmetric_matrices(self):
        rng = random.Random(1)
        for _ in range(20):
            a = [[rng.uniform(-1, 1) for _ in range(3)] for _ in range(3)]
            m = [[a[i][j] + a[j][i] for j in range(3)] for i in range(3)]
            values, vectors = symmetric_eigen(m)
            for value, vector in zip(values, vectors):
                product = [sum(m[i][j] * vector[j] for j in range(3)) for i in range(3)]
                for i in range(3):
                    self.assertAlmostEqual(product[i], value * vector[i], places=9)


class NormalTests(unittest.TestCase):
    def test_tilted_plane_normal_faces_viewpoint(self):
        # Plane z = 0.5 x, true normal (-0.5, 0, 1) / |.|
        rng = random.Random(3)
        cloud = [(x, y, 0.5 * x) for x, y in ((rng.uniform(-1, 1), rng.uniform(-1, 1)) for _ in range(2000))]
        expected = [-0.5 / math.sqrt(1.25), 0.0, 1 / math.sqrt(1.25)]

        (above,) = estimate_normals([(0.0, 0.0, 0.0)], cloud, radius=0.3, viewpoint=(0.0, 0.0, 5.0))
        (below,) = estimate_normals([(0.0, 0.0, 0.0)], cloud, radius=0.3, viewpoint=(0.0, 0.0, -5.0))
        for axis in range(3):
            self.assertAlmostEqual(above[axis], expected[axis], places=6)
            self.assertAlmostEqual(below[axis], -expected[axis], places=6)


class CloudTests(unittest.TestCase):
    def test_crop_and_voxel(self):
        points = [(0.01 * i, 0.0, 0.0) for i in range(100)]
        self.assertEqual(len(crop(points, WorkingArea(x=(0.2, 0.295)))), 10)
        reduced = voxel_downsample(points, 0.1)
        self.assertEqual(len(reduced), 10)
        self.assertAlmostEqual(reduced[0][0], 0.045)

    def test_load_xyz_and_ascii_ply(self):
        with tempfile.TemporaryDirectory() as folder:
            xyz = Path(folder, "a.xyz")
            xyz.write_text("# header\n0 0 0\n1,2,3\nnan 0 0\n")
            self.assertEqual(load_points(xyz), [(0.0, 0.0, 0.0), (1.0, 2.0, 3.0)])

            ply = Path(folder, "a.ply")
            ply.write_text(
                "ply\nformat ascii 1.0\nelement vertex 2\nproperty float y\n"
                "property float x\nproperty float z\nend_header\n1 2 3\n4 5 6\n"
            )
            self.assertEqual(load_points(ply), [(2.0, 1.0, 3.0), (5.0, 4.0, 6.0)])


class PoseTests(unittest.TestCase):
    def test_program_switches_tool_per_pass(self):
        poses = [Pose(0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0), Pose(0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0), Pose(1, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0)]
        lines = to_program(poses, precision=1).splitlines()
        self.assertEqual(
            lines,
            [
                "TOOL OFF",
                "LIN 0.0 0.0 0.0 0.0 0.0 -1.0",
                "TOOL ON",
                "LIN 1.0 0.0 0.0 0.0 0.0 -1.0",
                "TOOL OFF",
                "LIN 1.0 1.0 0.0 0.0 0.0 -1.0",
                "TOOL ON",
                "TOOL OFF",
            ],
        )

    def test_demo_poses_and_export(self):
        cloud = make_demo_cloud()
        from pcpath.slicer import generate_passes

        poses = passes_to_poses(generate_passes(cloud), cloud, 0.05, (0.0, 0.0, 1.0))
        self.assertGreater(len(poses), 200)
        for pose in poses:
            self.assertAlmostEqual(math.hypot(*pose.normal), 1.0)
            self.assertGreater(pose.nz, 0.8, "normals point up, towards the camera")
        with tempfile.TemporaryDirectory() as folder:
            write_csv(poses, Path(folder, "p.csv"))
            write_json(poses, Path(folder, "p.json"))
            self.assertEqual(len(Path(folder, "p.csv").read_text().splitlines()), len(poses) + 1)


if __name__ == "__main__":
    unittest.main()
