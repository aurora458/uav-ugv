import json
import hashlib
import math
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace as Obj
from urllib.error import HTTPError
from urllib.request import urlopen

from server import ROOT, ExperimentFile, FleetStore, create_server


def robot(name="tinyRobot_0", x=2.0):
    return Obj(name=name, location=Obj(x=x, y=3, yaw=0.5, level_name="L1"),
               mode=Obj(mode=2))


class FleetTests(unittest.TestCase):
    def test_packaged_trial_archives_match_manifest_hashes(self):
        dataset = json.loads((ROOT / "data/mission.json").read_text(encoding="utf-8"))
        for trial in dataset.get("runs", []):
            archive = ROOT / trial["csv"].lstrip("/")
            self.assertEqual(archive.parent, ROOT / "data/runs")
            self.assertEqual(hashlib.sha256(archive.read_bytes()).hexdigest(), trial["csvSha256"])

    def test_bundled_trace_aligns_with_airport_map_and_recorded_endpoint(self):
        dataset = json.loads((ROOT / "data/mission.json").read_text(encoding="utf-8"))
        plan = dataset["map"]
        self.assertTrue(all(0 <= i < len(plan["vertices"]) for lane in plan["lanes"] for i in lane))
        self.assertGreater(len(plan["walls"]), 0)
        replay = dataset["replay"]
        points = replay["samples"]
        self.assertEqual(points[0]["t"], 0)
        self.assertTrue(all(a["t"] < b["t"] for a, b in zip(points, points[1:])))
        self.assertEqual(points[-1]["t"], replay["duration"])
        goal = replay["goalPosition"]
        self.assertTrue(any(v["name"] == replay["goal"] and
                            math.hypot(v["x"] - goal["x"], v["y"] - goal["y"]) < .001
                            for v in plan["vertices"]))
        self.assertAlmostEqual(math.hypot(points[-1]["x"] - goal["x"], points[-1]["y"] - goal["y"]),
                               replay["arrivalErrorM"], places=5)

    def test_recorder_progress_uses_last_complete_numeric_row(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "experiment.csv"
            experiment = ExperimentFile(path)
            self.assertIsNone(experiment.read())
            path.write_text("time,algorithm_type,total_tasks,completed_tasks,total_experiment_time,"
                            "total_movement_distance,pending_tasks\n"
                            "2026-12-01 16:20:51,greedy_live,8,1,92.5,43.0,7\n"
                            "2026-12-01 16:21:00,greedy_live,8,2,100,50")
            row = experiment.read()
            self.assertEqual((row["total"], row["completed"], row["elapsed"], row["distance"]),
                             (8, 1, 92.5, 43.0))
            self.assertNotEqual(row["updatedAt"], path.stat().st_mtime)

    def test_fleet_updates_replace_previous_members_and_expire_independently(self):
        now = [100.0]
        store = FleetStore(True, clock=lambda: now[0])
        self.assertFalse(store.snapshot()["connected"])
        store.receive(Obj(name="tinyRobot", robots=[robot(), robot("tinyRobot_1")]))
        store.receive(Obj(name="tinyRobot", robots=[robot(x=4)]))
        now[0] += 9
        store.receive(Obj(name="deliveryRobot", robots=[robot("deliveryRobot_1")]))
        self.assertEqual(len(store.snapshot()["robots"]), 2)
        now[0] += 6
        self.assertEqual([r["name"] for r in store.snapshot()["robots"]], ["deliveryRobot_1"])
        now[0] += 20
        self.assertFalse(store.snapshot()["connected"])
        self.assertEqual(store.snapshot()["robots"], [])

    def test_invalid_coordinates_never_enter_the_map(self):
        store = FleetStore(True)
        store.receive(Obj(name="tinyRobot", robots=[robot(x=math.nan), robot("valid")]))
        self.assertEqual([r["name"] for r in store.snapshot()["robots"]], ["valid"])

    def test_http_replay_mode_and_limited_paths(self):
        server = create_server(0, FleetStore(False))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = "http://127.0.0.1:" + str(server.server_port)
        try:
            with urlopen(base + "/api/live") as res:
                self.assertEqual(json.load(res), dict(enabled=False, connected=False,
                                                     updatedAt=None, robots=[]))
                self.assertEqual(res.headers["Cache-Control"], "no-store")
            with urlopen(base + "/data/runs/greedy-original.csv") as res:
                self.assertEqual(res.read(), (ROOT / "data/runs/greedy-original.csv").read_bytes())
            manifest = json.loads((ROOT / "reproduction/models.json").read_text(encoding="utf-8"))
            dataset = json.loads((ROOT / "data/mission.json").read_text(encoding="utf-8"))
            published = {v["checkpointSha256"]: v["modelUrl"]
                         for v in dataset["training"]["variants"] if "modelUrl" in v}
            self.assertEqual(len(published), 2)
            for model in manifest.values():
                with urlopen(base + published[model["sha256"]]) as res:
                    self.assertEqual(res.headers["Content-Type"], "application/zip")
                    self.assertEqual(res.headers["Content-Disposition"],
                                     'attachment; filename="%s"' % model["file"])
                    self.assertEqual(hashlib.sha256(res.read()).hexdigest(), model["sha256"])
            for path in ("/models/unknown.zip", "/models/models.json",
                         "/models/../reproduction/ppo-no-sort.zip"):
                with self.assertRaises(HTTPError) as error:
                    urlopen(base + path)
                self.assertEqual(error.exception.code, 404)
            with self.assertRaises(HTTPError) as error:
                urlopen(base + "/server.py")
            self.assertEqual(error.exception.code, 404)
        finally:
            server.shutdown()
            server.server_close()
            thread.join()
