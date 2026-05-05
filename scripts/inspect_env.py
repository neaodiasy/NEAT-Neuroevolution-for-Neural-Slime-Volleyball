#!/usr/bin/env python
import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from env_utils import inspect_env, make_env


def main():
    spec = inspect_env()
    print(json.dumps(asdict(spec), indent=2))
    env = make_env(seed=0)
    obs = env.reset()
    next_obs, reward, done, info = env.step([0, 0, 0])
    print("sample_reset_obs:", obs.tolist())
    print("sample_reward:", reward, "done:", done)
    print("info_keys:", sorted(info.keys()))
    print("lives:", info["ale.lives"], info["ale.otherLives"])
    print("otherObs:", info["otherObs"].tolist())
    env.close()


if __name__ == "__main__":
    main()
