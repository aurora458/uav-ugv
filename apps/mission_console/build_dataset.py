"""Rebuild the dashboard map and verified replay from the recorded airport run."""
import argparse
import ast
import csv
import hashlib
import json
import math
import re
from pathlib import Path

import yaml


def read_yaml(path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def make_map(evidence):
    floor = read_yaml(evidence / "airport_terminal.building.yaml")["levels"]["L1"]
    a, b, measurement = floor["measurements"][0]
    pixels = floor["vertices"]
    scale = measurement["distance"][1] / math.hypot(pixels[a][0] - pixels[b][0],
                                                     pixels[a][1] - pixels[b][1])
    walls = [[round(value, 4) for value in (pixels[i][0]*scale, -pixels[i][1]*scale,
                                            pixels[j][0]*scale, -pixels[j][1]*scale)]
             for i, j, _ in floor["walls"]]
    vertices, lanes = [], []
    for file in sorted((evidence / "nav_graphs").glob("*.yaml")):
        graph = read_yaml(file)["levels"]["L1"]
        offset = len(vertices)
        vertices.extend(dict(x=round(x, 4), y=round(y, 4), name=props.get("name", ""))
                        for x, y, props in graph["vertices"])
        edges = {tuple(sorted((i+offset, j+offset))) for i, j, _ in graph["lanes"]}
        lanes.extend(sorted(edges))
    return dict(vertices=vertices, lanes=lanes, walls=walls)


def arrival_confirmed(traffic, robot, fleet, booking, last_sample, last_command, error):
    if error > .2:
        return False
    start = "Beginning new task [%s] for [%s/%s]" % (booking, fleet, robot)
    robot_task = "for [%s/%s]" % (fleet, robot)
    reached = "Robot [%s] has reached the destination for cmd_id %d" % (robot, last_command + 1)
    active = False
    for line in traffic.splitlines():
        timestamp = re.search(r"\[INFO\]\s+\[(\d+\.\d+)\]", line)
        if not timestamp:
            continue
        moment = float(timestamp.group(1))
        if "Beginning new task [" in line and robot_task in line:
            active = start in line and moment <= last_sample
        if active and line.endswith(reached) and 0 <= moment-last_sample <= 30:
            return True
    return False


def make_replay(evidence):
    log = (evidence / "go-to-place.log").read_text(encoding="utf-8")
    response = ast.literal_eval(log.split("Got response:", 1)[1].strip())
    if not response["success"]:
        raise ValueError("Task was not accepted")
    state = response["state"]
    robot = state["assigned_to"]["name"]
    goal = state["detail"]["phases"][0]["activity"]["description"]["waypoint"]
    graph = read_yaml(evidence / "nav_graphs" / "2.yaml")["levels"]["L1"]
    x, y, _ = next(v for v in graph["vertices"] if v[2].get("name") == goal)
    points = {}
    for file in ("position-trace.jsonl", "arrival-trace.jsonl"):
        for line in (evidence / file).read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            points[row["time"]] = row
    times = sorted(points)
    samples = [dict(t=round(t-times[0], 3), **points[t]["position"]) for t in times]
    final_error = math.hypot(samples[-1]["x"] - x, samples[-1]["y"] - y)
    if not math.isclose(final_error, points[times[-1]]["distance_to_goal"], abs_tol=.001):
        raise ValueError("Trajectory is in a different coordinate frame")
    start_node = next(v for v in graph["vertices"] if v[2].get("name") == "s03")
    if math.hypot(samples[0]["x"] - start_node[0], samples[0]["y"] - start_node[1]) > .5:
        raise ValueError("Unexpected start location")
    fleet = state["assigned_to"]["group"]
    booking = state["booking"]["id"]
    confirmed = arrival_confirmed((evidence/"traffic.log").read_text(encoding="utf-8"),
                                  robot, fleet, booking, times[-1], points[times[-1]]["command"],
                                  final_error)
    return dict(robot=robot, fleet=state["assigned_to"]["group"], start="s03", goal=goal,
                startPosition={k: samples[0][k] for k in ("x","y")},
                goalPosition=dict(x=x, y=y), arrivalErrorM=final_error,
                arrivalConfirmed=confirmed, requestId=booking, samples=samples, duration=samples[-1]["t"])


def make_benchmarks(repo):
    table = repo / "data_collect/analysis_results/experiment_results_table.md"
    labels = {"PPO Scheduler":"PPO 调度", "Greedy Strategy":"贪心策略",
              "Round-Robin Strategy":"轮询策略"}
    rows = []
    for line in table.read_text(encoding="utf-8").splitlines()[2:]:
        name, duration, variance, wait, distance = [s.strip() for s in line.strip("|").split("|")]
        avg, sd = map(float, duration.split("±"))
        rows.append(dict(name=labels[name], time=avg, sd=sd, variance=float(variance.split("±")[0]),
                         wait=float(wait.split("±")[0]), distance=float(distance.split("±")[0])))
    return rows


def summarize_run(label, csv_path, physics_step_ms):
    path = Path(csv_path)
    first_notification = None
    all_notified = None
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            issued = int(row["total_tasks"])
            elapsed = float(row["total_experiment_time"])
            if first_notification is None and issued:
                first_notification = elapsed
            if issued == 8 and all_notified is None:
                all_notified = elapsed
            if issued == 8 and int(row["completed_tasks"]) == 8:
                summary = dict(label=label, completed=8, total=8, elapsedSimSeconds=elapsed,
                            totalDistanceMeters=float(row["total_movement_distance"]),
                            releaseWindowSeconds=round(all_notified-first_notification, 2),
                            physicsStepMs=float(physics_step_ms),
                            csvSha256=hashlib.sha256(path.read_bytes()).hexdigest())
                return summary
    raise ValueError("Missing an eight-task completion record: " + str(path))


def package_run(label, filename, step, archive_dir):
    source = Path(filename).resolve()
    result = summarize_run(label, source, step)
    checksum = result["csvSha256"]
    name = source.name if source.parent == archive_dir and re.fullmatch(
        r"[a-z][a-z0-9-]*\.csv", source.name) else "run-" + checksum[:16] + ".csv"
    archive_dir.mkdir(exist_ok=True)
    target = archive_dir / name
    if source != target:
        contents = source.read_bytes()
        if hashlib.sha256(contents).hexdigest() != checksum:
            raise ValueError("The recorder file changed during export: " + str(source))
        if target.exists() and target.read_bytes() != contents:
            raise ValueError("A different archive already uses this name: " + name)
        if not target.exists():
            target.write_bytes(contents)
    result["csv"] = "/data/runs/" + name
    return result


def read_training(report, model_dir):
    training = json.loads(report.read_text(encoding="utf-8-sig"))
    published = json.loads((model_dir / "models.json").read_text(encoding="utf-8"))
    downloads = {}
    for model in published.values():
        name = model["file"]
        if not re.fullmatch(r"[a-z][a-z0-9-]*\.zip", name):
            raise ValueError("Unexpected published model filename: " + name)
        checksum = hashlib.sha256((model_dir / name).read_bytes()).hexdigest()
        if checksum != model["sha256"]:
            raise ValueError("Published model does not match its evaluation: " + name)
        downloads[checksum] = "/models/" + name
    for row in training["variants"]:
        model_url = downloads.get(row.get("checkpointSha256"))
        if model_url:
            row["modelUrl"] = model_url
    return training


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--training", type=Path, help="optional local training summary JSON")
    parser.add_argument("--run", nargs=3, action="append", default=[],
                        metavar=("LABEL", "RECORDER_CSV", "STEP_MS"),
                        help="include a completed eight-task airport run")
    args = parser.parse_args()
    app = Path(__file__).resolve().parent
    result = dict(map=make_map(args.evidence), replay=make_replay(args.evidence),
                  benchmarks=make_benchmarks(app.parents[1]),
                  sourceCommit="96bd78e3e6d554f9d464e5c8031df826026c68eb",
                  mapCommit="9c6eb30295c5716abbb0d30f0d8ddace348ee244")
    if args.training:
        result["training"] = read_training(args.training, app / "reproduction")
    if args.run:
        result["runs"] = [package_run(*run, app/"data"/"runs") for run in args.run]
    (app / "data/mission.json").write_text(json.dumps(result, ensure_ascii=False,
                                                     separators=(",", ":"))+"\n", encoding="utf-8")
