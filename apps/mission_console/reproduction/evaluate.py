"""Recheck the two airport dispatch policies in the upstream Gymnasium environment."""
import argparse
import hashlib
import json
import math
import random
import sys
from pathlib import Path


def evaluate(model, environment, seed):
    random.seed(seed)  # The original environment also uses Python's global RNG.
    env = environment()
    try:
        observation, _ = env.reset(seed=seed)
        reward_sum = 0.0
        while True:
            action, _ = model.predict(observation, deterministic=True)
            observation, reward, terminated, truncated, _ = env.step(int(action.item()))
            reward_sum += float(reward)
            if terminated or truncated:
                return dict(seed=seed, tasks=len(env.all_possible_tasks),
                            completed=env.completed_tasks, steps=env.step_count,
                            terminated=bool(terminated), truncated=bool(truncated),
                            reward=reward_sum)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", choices=("no-sort", "full"))
    args = parser.parse_args()
    from stable_baselines3 import PPO
    import torch

    root = Path(__file__).resolve().parent
    manifest = json.loads((root / "models.json").read_text(encoding="utf-8"))
    entry = manifest[args.policy]
    archive = root / entry["file"]
    checksum = hashlib.sha256(archive.read_bytes()).hexdigest()
    if checksum != entry["sha256"]:
        raise SystemExit("Checkpoint checksum mismatch: " + archive.name)
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(root.parents[2] / "rl_dispatcher" / "rl_dispatcher"))
    from mock_env import MockRMFEnv

    torch.set_num_threads(1)
    model = PPO.load(archive, device="cpu")
    if model.num_timesteps != entry["steps"]:
        raise SystemExit("Unexpected training step")
    for expected in entry["heldOut"]:
        actual = evaluate(model, MockRMFEnv, expected["seed"])
        print(json.dumps(actual))
        for key, value in expected.items():
            if key == "reward" and math.isclose(value, actual[key], abs_tol=1e-5):
                continue
            if actual[key] != value:
                raise SystemExit(f'Seed {expected["seed"]}: {key} differs from the archived evaluation')
    print(f'{archive.name}: {len(entry["heldOut"])} episodes match. SHA-256 {checksum}')


if __name__ == "__main__":
    main()
