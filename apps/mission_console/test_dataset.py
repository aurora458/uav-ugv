import csv
import tempfile
import unittest
from pathlib import Path

try:
    import yaml
except ImportError:
    yaml = None


@unittest.skipUnless(yaml, "PyYAML is optional and used only to rebuild the dataset")
class RunSummaryTests(unittest.TestCase):
    def test_archive_uses_first_full_completion_and_measured_release_window(self):
        from build_dataset import package_run
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "run.csv"
            with path.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(("total_tasks", "completed_tasks", "total_experiment_time", "total_movement_distance"))
                writer.writerows(((0,0,0,0), (1,0,5,2), (8,5,140,73),
                                  (8,8,535,215), (8,8,540,216)))
            archives = Path(folder) / "runs"
            result = package_run("测试", path, "1", archives)
            self.assertEqual((result["completed"], result["total"]), (8, 8))
            self.assertEqual(result["releaseWindowSeconds"], 135)
            self.assertEqual(result["elapsedSimSeconds"], 535)
            self.assertEqual(result["totalDistanceMeters"], 215)
            self.assertEqual((archives / Path(result["csv"]).name).read_bytes(), path.read_bytes())
