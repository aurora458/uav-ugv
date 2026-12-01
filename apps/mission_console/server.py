"""Local read-only dashboard for an Open-RMF simulation, with an offline replay."""
import argparse
import csv
import json
import math
import re
import signal
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parent
ASSETS = {
    "/": ("static/index.html", "text/html; charset=utf-8"),
    "/index.html": ("static/index.html", "text/html; charset=utf-8"),
    "/app.js": ("static/app.js", "text/javascript; charset=utf-8"),
    "/app.css": ("static/app.css", "text/css; charset=utf-8"),
    "/data/mission.json": ("data/mission.json", "application/json; charset=utf-8"),
}
PUBLISHED_MODELS = {
    "/models/ppo-no-sort.zip": "ppo-no-sort.zip",
    "/models/ppo-full-best.zip": "ppo-full-best.zip",
}
MODES = ("空闲", "充电", "行驶中", "暂停", "等待", "紧急停止", "返航", "停靠",
         "适配器错误", "清洁")


class ExperimentFile:
    def __init__(self, path):
        self.path = path

    def read(self):
        latest = None
        try:
            with self.path.open(encoding="utf-8-sig", newline="") as source:
                for row in csv.DictReader(source):
                    if None in row or any(v in (None, "") for v in row.values()):
                        continue
                    try:
                        recorded = datetime.fromisoformat(row["time"]).timestamp()
                        total = int(row["total_tasks"])
                        completed = int(row["completed_tasks"])
                        elapsed = float(row["total_experiment_time"])
                        distance = float(row["total_movement_distance"])
                    except (KeyError, ValueError, TypeError):
                        continue
                    if 0 <= completed <= total and all(math.isfinite(v) and v >= 0
                                                       for v in (elapsed, distance)):
                        latest = dict(algorithm=row.get("algorithm_type", ""), total=total,
                                      completed=completed, elapsed=elapsed, distance=distance,
                                      updatedAt=recorded)
        except (OSError, UnicodeError, csv.Error):
            return None
        return latest


class FleetStore:
    def __init__(self, enabled, clock=time.time, experiment=None):
        self.enabled = enabled
        self.clock = clock
        self.experiment = experiment
        self.updated_at = None
        self.fleets = {}
        self.lock = threading.Lock()

    def receive(self, msg):
        now = self.clock()
        robots = []
        for robot in msg.robots:
            pos = robot.location
            if not all(math.isfinite(v) for v in (pos.x, pos.y, pos.yaw)):
                continue
            mode = robot.mode.mode
            robots.append(dict(name=robot.name, fleet=msg.name, x=pos.x, y=pos.y,
                               yaw=pos.yaw, level=pos.level_name, updatedAt=now,
                               mode=MODES[mode] if 0 <= mode < len(MODES) else str(mode)))
        with self.lock:
            self.fleets[msg.name] = (now, robots)
            self.updated_at = now

    def snapshot(self):
        cutoff = self.clock() - 12
        with self.lock:
            active = self.updated_at is not None and self.updated_at >= cutoff
            robots = [r for updated, group in self.fleets.values() if updated >= cutoff
                      for r in group]
            snapshot = dict(enabled=self.enabled, connected=active, updatedAt=self.updated_at,
                            robots=sorted(robots, key=lambda r: (r["fleet"], r["name"])))
        if self.experiment:
            row = self.experiment.read()
            if row is not None:
                snapshot["experiment"] = row
        return snapshot


def create_server(port, store):
    class Handler(BaseHTTPRequestHandler):
        def send_content(self, with_body):
            path = urlsplit(self.path).path
            archive = re.fullmatch(r"/data/runs/([a-z][a-z0-9-]*\.csv)", path)
            asset = ("data/runs/" + archive[1], "text/csv; charset=utf-8") if archive else ASSETS.get(path)
            attachment = archive[1] if archive else PUBLISHED_MODELS.get(path)
            if path in PUBLISHED_MODELS:
                asset = ("reproduction/" + attachment, "application/zip")
            if path == "/api/live":
                body = json.dumps(store.snapshot(), ensure_ascii=False,
                                  allow_nan=False).encode("utf-8")
                mime = "application/json; charset=utf-8"
            elif asset:
                filename, mime = asset
                try:
                    body = (ROOT / filename).read_bytes()
                except FileNotFoundError:
                    self.send_error(404)
                    return
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            if attachment:
                self.send_header("Content-Disposition", 'attachment; filename="%s"' % attachment)
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            if with_body:
                self.wfile.write(body)

        def do_GET(self):
            self.send_content(True)

        def do_HEAD(self):
            self.send_content(False)

        def log_message(self, fmt, *args):
            if self.path != "/api/live":
                super().log_message(fmt, *args)

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--live", action="store_true", help="subscribe to ROS 2 /fleet_states")
    parser.add_argument("--experiment-csv", type=Path, help="read progress from a project recorder CSV")
    args = parser.parse_args()
    experiment = ExperimentFile(args.experiment_csv) if args.experiment_csv else None
    store = FleetStore(args.live, experiment=experiment)
    node = None
    thread = None
    server = create_server(args.port, store)
    try:
        if args.live:
            try:
                import rclpy
                from rclpy.executors import ExternalShutdownException
                from rclpy.qos import qos_profile_sensor_data
                from rclpy.signals import SignalHandlerOptions
                from rmf_fleet_msgs.msg import FleetState
            except ImportError:
                parser.exit(2, "Live mode requires ROS 2 Humble and rmf_fleet_msgs. "
                               "Source the airport ROS environment first.\n")
            def stop_server(_signum, _frame):
                raise SystemExit(0)

            def spin_reader():
                try:
                    rclpy.spin(node)
                except ExternalShutdownException:
                    pass

            rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
            signal.signal(signal.SIGTERM, stop_server)
            node = rclpy.create_node("mission_console_reader")
            node.create_subscription(FleetState, "/fleet_states", store.receive, qos_profile_sensor_data)
            thread = threading.Thread(target=spin_reader, daemon=True)
            thread.start()
        print("Mission console: http://127.0.0.1:%d/" % server.server_port, flush=True)
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        if node is not None:
            if rclpy.ok():
                rclpy.shutdown()
            if thread is not None:
                thread.join(timeout=3)
            node.destroy_node()


if __name__ == "__main__":
    main()
