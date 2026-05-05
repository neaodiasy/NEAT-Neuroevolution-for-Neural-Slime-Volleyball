"""Environment helpers for SlimeVolley NEAT experiments."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


try:
    import gym
    from gym import spaces
except Exception as exc:  # pragma: no cover
    raise RuntimeError("gym must be installed in the selected virtualenv") from exc

try:
    import slimevolleygym  # noqa: F401
    from slimevolleygym.slimevolley import SlimeVolleyEnv
except Exception as exc:  # pragma: no cover
    raise RuntimeError("slimevolleygym must be installed in the selected virtualenv") from exc


if not hasattr(np, "bool8"):
    np.bool8 = np.bool_  # type: ignore[attr-defined]


SLIME_ENV_ID = "SlimeVolley-v0"


@dataclass(frozen=True)
class EnvSpec:
    env_id: str
    observation_shape: Tuple[int, ...]
    observation_dim: int
    action_space_type: str
    action_dim: int
    action_table: Optional[List[List[int]]]
    controlled_side: str
    reward_perspective: str
    notes: List[str]


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def make_env(seed: Optional[int] = None, use_gym_make: bool = False):
    """Create SlimeVolley without mutating installed source files.

    Direct construction avoids Gym's passive checker incompatibility with
    NumPy 2 while preserving the environment API used by the original package.
    """
    env = gym.make(SLIME_ENV_ID) if use_gym_make else SlimeVolleyEnv()
    if seed is not None:
        env.seed(int(seed))
    return env


def reset_env(env, seed: Optional[int] = None):
    if seed is not None and hasattr(env, "seed"):
        env.seed(int(seed))
    return env.reset()


def inspect_env(seed: int = 0) -> EnvSpec:
    env = make_env(seed=seed)
    obs_space = env.observation_space
    action_space = env.action_space
    obs_shape = tuple(obs_space.shape or ())
    obs_dim = int(np.prod(obs_shape))

    action_table = getattr(env, "action_table", None)
    if isinstance(action_space, spaces.MultiBinary):
        action_dim = int(action_space.n)
        action_type = "MultiBinary"
    elif isinstance(action_space, spaces.Discrete):
        action_dim = int(action_space.n)
        action_type = "Discrete"
    elif isinstance(action_space, spaces.Box):
        action_dim = int(np.prod(action_space.shape))
        action_type = "Box"
    else:
        action_dim = int(np.prod(getattr(action_space, "shape", (1,))))
        action_type = type(action_space).__name__

    notes = [
        "Default SlimeVolleyEnv controls the right-side agent.",
        "Reward is from the right agent perspective; positive means the NEAT-controlled right agent scored.",
        "Observations are already mirrored into each agent's perspective by Agent.updateState().",
        "info contains otherObs, state, otherState, ale.lives, and ale.otherLives.",
    ]
    env.close()
    return EnvSpec(
        env_id=SLIME_ENV_ID,
        observation_shape=obs_shape,
        observation_dim=obs_dim,
        action_space_type=action_type,
        action_dim=action_dim,
        action_table=[list(map(int, row)) for row in action_table] if action_table is not None else None,
        controlled_side="right",
        reward_perspective="right_agent",
        notes=notes,
    )


def action_from_outputs(outputs: Sequence[float], action_space, action_table=None, mode: str = "binary"):
    values = np.asarray(outputs, dtype=np.float32)
    if mode == "table" and action_table is not None:
        table = np.asarray(action_table, dtype=np.int8)
        if len(values) < len(table):
            values = np.pad(values, (0, len(table) - len(values)), constant_values=-1e9)
        idx = int(np.argmax(values[: len(table)]))
        return table[idx].copy()
    if isinstance(action_space, spaces.MultiBinary):
        n = int(action_space.n)
        if len(values) < n:
            values = np.pad(values, (0, n - len(values)))
        if n == 3:
            # SlimeVolley interprets action[0] as forward, action[1] as backward,
            # and cancels horizontal motion if both are positive. Decode the two
            # horizontal outputs as a mutually exclusive choice and keep jump as
            # an independent binary control.
            action = np.zeros(3, dtype=np.int8)
            if values[0] > values[1] and values[0] > 0.0:
                action[0] = 1
            elif values[1] > values[0] and values[1] > 0.0:
                action[1] = 1
            action[2] = 1 if values[2] > 0.0 else 0
            return action
        return (values[:n] > 0.0).astype(np.int8)
    if isinstance(action_space, spaces.Discrete):
        idx = int(np.argmax(values[: action_space.n]))
        if action_table is not None:
            return action_table[idx]
        return idx
    if isinstance(action_space, spaces.Box):
        low = np.asarray(action_space.low).reshape(-1)
        high = np.asarray(action_space.high).reshape(-1)
        clipped = np.clip(values[: len(low)], -1.0, 1.0)
        return (low + (clipped + 1.0) * 0.5 * (high - low)).reshape(action_space.shape)
    raise TypeError(f"Unsupported action space: {action_space}")


def policy_action(policy, obs, action_space, action_table=None, mode: str = "binary"):
    outputs = policy.activate(np.asarray(obs, dtype=np.float32).reshape(-1))
    return action_from_outputs(outputs, action_space, action_table, mode=mode)


def save_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")


def load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def flatten_obs(obs) -> np.ndarray:
    return np.asarray(obs, dtype=np.float32).reshape(-1)


def encode_observation(obs, mode: str = "raw") -> np.ndarray:
    raw = flatten_obs(obs)
    if mode == "raw":
        return raw
    if mode != "augmented":
        raise ValueError(f"Unsupported observation mode: {mode}")
    if raw.size < 12:
        return raw
    x, y, vx, vy, bx, by, bvx, bvy, ox, oy, ovx, ovy = raw[:12]
    dx = bx - x
    dy = by - y
    rel_vx = bvx - vx
    rel_vy = bvy - vy
    ground_y = 0.15
    gravity = -2.94  # SlimeVolley gravity in normalized observation units.
    a = 0.5 * gravity
    b = float(bvy)
    c = float(by - ground_y)
    disc = max(0.0, b * b - 4.0 * a * c)
    roots = []
    if abs(a) > 1e-8:
        sqrt_disc = float(np.sqrt(disc))
        roots = [(-b + sqrt_disc) / (2.0 * a), (-b - sqrt_disc) / (2.0 * a)]
    positive_roots = [r for r in roots if r > 0.0 and np.isfinite(r)]
    t_ground = min(positive_roots) if positive_roots else 0.0
    t_ground = float(np.clip(t_ground, 0.0, 3.0))
    landing_x = float(np.clip(bx + bvx * t_ground, -2.4, 2.4))
    receive_target = float(np.clip(landing_x, 0.25, 2.2))
    features = np.asarray(
        [
            dx,
            dy,
            rel_vx,
            rel_vy,
            ox - x,
            oy - y,
            ovx - vx,
            ovy - vy,
            1.0 if bx > 0.0 else -1.0,
            1.0 if bvx > 0.0 else -1.0,
            landing_x,
            receive_target,
            receive_target - x,
            abs(receive_target - x),
            t_ground / 3.0,
            1.0 if by < 0.55 and bvy < 0.0 else -1.0,
        ],
        dtype=np.float32,
    )
    return np.concatenate([raw, features])


def summarize_actions(actions: Iterable[Sequence[int]]) -> Dict[str, Any]:
    arr = np.asarray(list(actions), dtype=np.int8)
    if arr.size == 0:
        return {"constant_action": True, "unique_actions": 0, "action_switch_rate": 0.0, "action_entropy": 0.0}
    unique = np.unique(arr, axis=0)
    switches = 0 if len(arr) < 2 else int(np.any(arr[1:] != arr[:-1], axis=1).sum())
    _, counts = np.unique(arr, axis=0, return_counts=True)
    probs = counts.astype(np.float64) / max(1, counts.sum())
    entropy = float(-(probs * np.log(probs + 1e-12)).sum())
    max_entropy = float(np.log(min(8, max(1, len(arr)))))
    return {
        "constant_action": bool(len(unique) <= 1),
        "unique_actions": int(len(unique)),
        "action_switch_rate": float(switches / max(1, len(arr) - 1)),
        "action_entropy": float(entropy / max(1e-12, max_entropy)),
        "mean_action": arr.mean(axis=0).round(4).tolist(),
    }
