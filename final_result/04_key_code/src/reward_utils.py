"""Dense reward shaping and behavior diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence

import numpy as np


@dataclass
class RewardWeights:
    outcome: float = 10.0
    point: float = 1.5
    draw_bonus: float = 1.0
    win_bonus: float = 4.0
    survival: float = 0.0005
    positioning: float = 0.012
    contact_proxy: float = 0.02
    return_proxy: float = 0.006
    anti_constant: float = 0.45
    anti_passive_loss: float = 0.6
    complexity: float = 0.002


def shaping_from_transition(obs, next_obs, reward: float, done: bool, weights: RewardWeights) -> float:
    """Source-based dense terms from SlimeVolley's documented 12D relative state.

    The environment scales all state values by 10. In the right-agent view,
    larger self x means deeper in own half; ball x > 0 means ball is on or
    approaching the controlled side of the court.
    """
    o = np.asarray(obs, dtype=np.float32)
    n = np.asarray(next_obs, dtype=np.float32)
    shaped = float(reward) * weights.point

    self_x, self_y = n[0], n[1]
    ball_x, ball_y, ball_vx = n[4], n[5], n[6]
    ball_on_our_side = ball_x > 0.0
    ball_coming = ball_vx > 0.0

    if ball_on_our_side or ball_coming:
        target_x = np.clip(ball_x + 0.08 * ball_vx, 0.25, 2.15)
        shaped += weights.positioning * (1.0 - min(2.0, abs(self_x - target_x)))

    dist = float(np.linalg.norm([self_x - ball_x, self_y - ball_y]))
    shaped += weights.contact_proxy * np.exp(-2.2 * dist)

    if dist < 0.35 and ball_vx < 0:
        shaped += weights.return_proxy * abs(float(ball_vx))

    shaped += weights.survival
    return shaped


def terminal_bonus(score: float, weights: RewardWeights) -> float:
    bonus = weights.outcome * score
    if score >= 0:
        bonus += weights.draw_bonus
    if score > 0:
        bonus += weights.win_bonus
    elif score < 0:
        bonus -= weights.anti_passive_loss
    return float(bonus)


def action_diversity_penalty(action_summary: Dict[str, object], weights: RewardWeights) -> float:
    if action_summary.get("constant_action"):
        return -weights.anti_constant
    switch_rate = float(action_summary.get("action_switch_rate", 0.0))
    if switch_rate < 0.01:
        return -weights.anti_constant * 0.5
    return 0.0


def complexity_penalty(nodes: int, enabled_connections: int, weights: RewardWeights) -> float:
    excess = max(0, nodes - 8) + 0.25 * max(0, enabled_connections - 30)
    return -weights.complexity * excess


def behavior_metrics(states: Sequence[Sequence[float]], actions: Sequence[Sequence[int]]) -> Dict[str, float]:
    if not states:
        return {"mean_ball_dist": 0.0, "our_side_fraction": 0.0, "mean_abs_ball_vx": 0.0}
    arr = np.asarray(states, dtype=np.float32)
    dist = np.linalg.norm(arr[:, [0, 1]] - arr[:, [4, 5]], axis=1)
    return {
        "mean_ball_dist": float(dist.mean()),
        "our_side_fraction": float((arr[:, 4] > 0).mean()),
        "mean_abs_ball_vx": float(np.abs(arr[:, 6]).mean()),
    }
