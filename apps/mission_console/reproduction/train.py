"""Train an airport dispatch policy using the upstream node's offline methods."""
import argparse
import ast
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch as th
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import (
    CheckpointCallback, EvalCallback, StopTrainingOnRewardThreshold,
)
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed

from evaluate import evaluate


VARIANTS = {
    "no-sort": ("rl_dispatcher_node_version_1.py", "dispatching_ppo_final_no_sort.zip"),
    "full": ("rl_dispatcher_node.py", "dispatching_ppo_final.zip"),
}


def checked_source(repo, path):
    relative = path.relative_to(repo).as_posix()
    recorded = subprocess.check_output(["git", "-C", repo, "show", "HEAD:" + relative])
    contents = path.read_bytes().replace(b"\r\n", b"\n")
    if contents != recorded.replace(b"\r\n", b"\n"):
        raise ValueError(f"Source differs from the checked-out commit: {relative}")
    return contents


def offline_host(source, path, environment):
    tree = ast.parse(source, filename=str(path))
    node = next(item for item in tree.body if isinstance(item, ast.ClassDef)
                and item.name == "RLDispatcherNode")
    names = {"_init_rl_model", "start_training"}
    methods = [item for item in node.body if isinstance(item, ast.FunctionDef)
               and item.name in names]
    if {item.name for item in methods} != names:
        raise ValueError(f"Missing upstream training methods in {path.name}")
    # Only the logger and shutdown lifecycle need a stand-in for offline training.
    namespace = {**globals(), "MockRMFEnv": environment,
                 "rclpy": SimpleNamespace(shutdown=lambda: None)}
    exec(compile(ast.Module(body=methods, type_ignores=[]), str(path), "exec"), namespace)
    host = type("OfflineTrainingHost", (), {name: namespace[name] for name in names})()
    host.get_logger = lambda: SimpleNamespace(info=lambda message: print(message, flush=True))
    host.mode = "train"
    host.rl_env = environment()
    return host


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", choices=VARIANTS)
    parser.add_argument("--source", required=True, type=Path, help="Path to the Git checkout")
    parser.add_argument("--output", required=True, type=Path, help="New run directory")
    args = parser.parse_args()
    repo = args.source.resolve()
    output = args.output.resolve()
    package = repo / "rl_dispatcher" / "rl_dispatcher"
    node_name, checkpoint_name = VARIANTS[args.policy]
    node_path = package / node_name
    node_source = checked_source(repo, node_path)
    env_source = checked_source(repo, package / "mock_env.py")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(package))
    from mock_env import MockRMFEnv

    output.mkdir(parents=True, exist_ok=False)
    os.chdir(output)
    th.set_num_threads(1)
    set_random_seed(42)
    host = offline_host(node_source, node_path, MockRMFEnv)
    host._init_rl_model()
    start = time.monotonic()
    host.start_training(total_timesteps=1_000_000)
    elapsed = time.monotonic() - start

    checkpoint = output / "rl_models" / checkpoint_name
    model = PPO.load(checkpoint, device="cpu")
    report = {
        "policy": args.policy,
        "host": platform.platform(),
        "seed": 42,
        "source_commit": subprocess.check_output(
            ["git", "-C", repo, "rev-parse", "HEAD"], text=True).strip(),
        "source_sha256": {node_name: hashlib.sha256(node_source).hexdigest(),
                          "mock_env.py": hashlib.sha256(env_source).hexdigest()},
        "timesteps": model.num_timesteps,
        "elapsed_seconds": elapsed,
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "held_out": [evaluate(model, MockRMFEnv, seed) for seed in range(1000, 1010)],
    }
    (output / "evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
