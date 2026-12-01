"""Rebuild the dashboard map and verified replay from the recorded airport run."""
import argparse
import ast
import csv
import hashlib
import io
import json
import math
import re
from pathlib import Path

def read_yaml(path):
    import yaml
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


def summarize_run(label, csv_path, physics_step_ms, observation_note=None):
    return summarize_snapshot(label, Path(csv_path).read_bytes(), physics_step_ms, observation_note)


def summarize_snapshot(label, contents, physics_step_ms, observation_note=None):
    step = float(physics_step_ms)
    if not math.isfinite(step) or step <= 0:
        raise ValueError("Physics step must be positive and finite")
    if observation_note is not None and not observation_note.strip():
        raise ValueError("An observation requires an explanation")

    first_notification = None
    all_notified = None
    latest = None
    stream = io.StringIO(contents.decode("utf-8-sig"), newline="")
    reader = csv.DictReader(stream)
    required = {"total_tasks", "completed_tasks", "total_experiment_time", "total_movement_distance"}
    if not required.issubset(reader.fieldnames or ()):
        raise ValueError("Recorder CSV is missing required columns")
    for row in reader:
        # A running recorder may leave a final row without all its fields.
        if None in row or any(value is None or not value.strip() for value in row.values()):
            continue
        try:
            issued = int(row["total_tasks"])
            completed = int(row["completed_tasks"])
            elapsed = float(row["total_experiment_time"])
            distance = float(row["total_movement_distance"])
        except ValueError:
            if observation_note is not None:
                continue
            raise
        if not (0 <= completed <= issued <= 8 and math.isfinite(elapsed) and elapsed >= 0
                and math.isfinite(distance) and distance >= 0):
            if observation_note is not None:
                continue
            raise ValueError("Invalid recorder sample")
        if issued and first_notification is None:
            first_notification = elapsed
        if issued == 8 and all_notified is None:
            all_notified = elapsed
        latest = (completed, issued, elapsed, distance)
        if completed == 8:
            if observation_note is not None:
                raise ValueError("Observed run reached 8/8; archive it with --run")
            break
    if latest is None:
        raise ValueError("No valid recorder samples")
    completed, issued, elapsed, distance = latest
    if observation_note is None and completed != 8:
        raise ValueError("Missing an eight-task completion record")
    result = dict(label=label, completed=completed, total=issued, elapsedSimSeconds=elapsed,
                  totalDistanceMeters=distance, releaseWindowSeconds=None if all_notified is None
                  else round(all_notified - first_notification, 2), physicsStepMs=step,
                  csvSha256=hashlib.sha256(contents).hexdigest())
    if observation_note is not None:
        result.update(status="observed", note=observation_note.strip())
    return result


def package_run(label, filename, step, archive_dir, observation_note=None):
    source = Path(filename).resolve()
    contents = source.read_bytes()
    result = summarize_snapshot(label, contents, step, observation_note)
    checksum = result["csvSha256"]
    name = source.name if source.parent == archive_dir and re.fullmatch(
        r"[a-z][a-z0-9-]*\.csv", source.name) else "run-" + checksum[:16] + ".csv"
    archive_dir.mkdir(exist_ok=True)
    target = archive_dir / name
    if source != target:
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
    parser.add_argument("--observed-run", nargs=4, action="append", default=[],
                        metavar=("LABEL", "RECORDER_CSV", "STEP_MS", "NOTE"),
                        help="include a recorder snapshot that stopped before 8/8")
    args = parser.parse_args()
    app = Path(__file__).resolve().parent
    result = dict(map=make_map(args.evidence), replay=make_replay(args.evidence),
                  benchmarks=make_benchmarks(app.parents[1]),
                  sourceCommit="96bd78e3e6d554f9d464e5c8031df826026c68eb",
                  mapCommit="9c6eb30295c5716abbb0d30f0d8ddace348ee244")
    if args.training:
        result["training"] = read_training(args.training, app / "reproduction")
    if args.run or args.observed_run:
        archive_dir = app / "data" / "runs"
        result["runs"] = [package_run(*run, archive_dir) for run in args.run]
        result["runs"].extend(package_run(label, filename, step, archive_dir, note)
                              for label, filename, step, note in args.observed_run)
    (app / "data/mission.json").write_text(json.dumps(result, ensure_ascii=False,
                                                     separators=(",", ":"))+"\n", encoding="utf-8")
