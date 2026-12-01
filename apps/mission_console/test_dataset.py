import csv
import hashlib
import tempfile
import unittest
from pathlib import Path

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


    def test_observation_skips_partial_and_nonfinite_samples_and_keeps_raw_bytes(self):
        from build_dataset import package_run, summarize_run
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "trial.csv"
            path.write_bytes(
                b"total_tasks,completed_tasks,total_experiment_time,total_movement_distance,active_tasks\n"
                b"1,0,5,0,1\n8,1,35,7.3,7\n8,2,nan,8,6\n8,3,45,9")
            result = package_run("test", path, 15, Path(folder) / "runs", "stopped")
            self.assertEqual((result["completed"], result["total"], result["elapsedSimSeconds"],
                              result["totalDistanceMeters"], result["releaseWindowSeconds"]),
                             (1, 8, 35, 7.3, 30))
            self.assertEqual((result["status"], result["note"]), ("observed", "stopped"))
            self.assertEqual(result["csvSha256"], hashlib.sha256(path.read_bytes()).hexdigest())
            self.assertEqual((Path(folder) / "runs" / Path(result["csv"]).name).read_bytes(),
                             path.read_bytes())
            with self.assertRaises(ValueError):
                summarize_run("test", path, 15)

    def test_incomplete_release_has_no_full_window_and_observation_rejects_completion(self):
        from build_dataset import summarize_run
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "trial.csv"
            header = "total_tasks,completed_tasks,total_experiment_time,total_movement_distance\n"
            path.write_text(header + "2,1,10,3\n")
            result = summarize_run("test", path, 5, "stopped")
            self.assertEqual((result["completed"], result["total"]), (1, 2))
            self.assertIsNone(result["releaseWindowSeconds"])
            with self.assertRaisesRegex(ValueError, "eight-task completion"):
                summarize_run("test", path, 5)
            path.write_text(header + "8,8,20,5\n8,8,21")
            with self.assertRaisesRegex(ValueError, "archive it with --run"):
                summarize_run("test", path, 5, "stopped")
            self.assertEqual(summarize_run("test", path, 5)["elapsedSimSeconds"], 20)
