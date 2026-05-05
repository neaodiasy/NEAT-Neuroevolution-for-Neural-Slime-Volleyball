"""Stronger v2 training utilities for SlimeVolley NEAT."""

from __future__ import annotations

import copy
import csv
import math
import random
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import neat
import numpy as np
from slimevolleygym import slimevolley as sv

from env_utils import action_from_outputs, encode_observation, make_env, reset_env, save_json, summarize_actions
from neat_utils import genome_stats, make_network


DESCRIPTOR_DIM = 14


class V2Reporter(neat.reporting.BaseReporter):
    def __init__(self, run_dir: Path):
        self.run_dir = run_dir
        self.generation = -1
        self.history_path = run_dir / "history.csv"

    def start_generation(self, generation):
        self.generation = generation

    def post_evaluate(self, config, population, species, best_genome):
        fitnesses = [g.fitness for g in population.values() if g.fitness is not None]
        enabled = [genome_stats(g)["enabled_connections"] for g in population.values()]
        nodes = [genome_stats(g)["nodes"] for g in population.values()]
        robust_scores = [getattr(g, "v2_robust_mean_score") for g in population.values() if getattr(g, "v2_robust_mean_score", None) is not None]
        robust_fitnesses = [getattr(g, "v2_robust_fitness") for g in population.values() if getattr(g, "v2_robust_fitness", None) is not None]
        pop_acts = Counter()
        for genome in population.values():
            pop_acts.update(genome_stats(genome)["activation_counts"])
        row = {
            "generation": self.generation,
            "best_fitness": max(fitnesses) if fitnesses else None,
            "mean_fitness": float(np.mean(fitnesses)) if fitnesses else None,
            "species_count": len(species.species),
            "nodes": genome_stats(best_genome)["nodes"],
            "enabled_connections": genome_stats(best_genome)["enabled_connections"],
            "best_nodes": genome_stats(best_genome)["nodes"],
            "best_enabled_connections": genome_stats(best_genome)["enabled_connections"],
            "mean_nodes": float(np.mean(nodes)) if nodes else None,
            "mean_enabled_connections": float(np.mean(enabled)) if enabled else None,
            "activation_counts": str(genome_stats(best_genome)["activation_counts"]),
            "best_activation_counts": str(genome_stats(best_genome)["activation_counts"]),
            "population_activation_counts": str(dict(sorted(pop_acts.items()))),
            "best_robust_mean_score": max(robust_scores) if robust_scores else getattr(best_genome, "v2_robust_mean_score", None),
            "best_robust_fitness": max(robust_fitnesses) if robust_fitnesses else getattr(best_genome, "v2_robust_fitness", None),
            "best_action_entropy": getattr(best_genome, "v2_action_entropy", None),
            "best_contact_proxy": getattr(best_genome, "v2_contact_proxy", None),
            "best_min_ball_dist": getattr(best_genome, "v2_min_ball_dist", None),
            "best_return_fraction": getattr(best_genome, "v2_return_fraction", None),
            "best_return_events": getattr(best_genome, "v2_return_events", None),
            "best_clear_fraction": getattr(best_genome, "v2_clear_fraction", None),
            "best_left_clear_depth": getattr(best_genome, "v2_left_clear_depth", None),
            "best_novelty": getattr(best_genome, "v2_novelty", None),
        }
        self.history_path.parent.mkdir(parents=True, exist_ok=True)
        exists = self.history_path.exists()
        with self.history_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if not exists:
                writer.writeheader()
            writer.writerow(row)


def _entropy(actions: Sequence[Sequence[int]]) -> float:
    return float(summarize_actions(actions).get("action_entropy", 0.0))


def _weak_baseline_action(env, other_obs, rng: np.random.Generator, progress: float, delayed: List[List[int]]):
    base = np.asarray(env.policy.predict(other_obs), dtype=np.int8)
    noise_prob = 0.72 * (1.0 - progress) + 0.04
    dropout_prob = 0.45 * (1.0 - progress)
    delay_prob = 0.55 * (1.0 - progress)
    if delayed and rng.random() < delay_prob:
        action = np.asarray(delayed[-1], dtype=np.int8)
    else:
        action = base.copy()
    if rng.random() < dropout_prob:
        action[:] = 0
    if rng.random() < noise_prob:
        mask = rng.random(3) < 0.45
        random_bits = rng.integers(0, 2, size=3)
        action[mask] = random_bits[mask]
    delayed.append(base.astype(int).tolist())
    if len(delayed) > 6:
        delayed.pop(0)
    return action


def _setup_drill_state(env, rng: np.random.Generator, progress: float) -> None:
    """Place the live game into a controlled receive/return drill.

    The drill keeps SlimeVolley physics intact but removes the random serve
    delay and starts the ball on/near the right side, moving toward the NEAT
    agent. Higher progress increases speed and placement variation.
    """
    p = float(np.clip(progress, 0.0, 1.0))
    game = env.game
    right = game.agent_right
    left = game.agent_left
    ball = game.ball
    margin = 0.25
    min_x = sv.REF_WALL_WIDTH / 2 + right.r + margin
    max_x = sv.REF_W / 2 - right.r - margin

    right.x = float(rng.uniform(min_x + 0.2, max_x - 0.2))
    right.y = sv.REF_U
    right.vx = right.vy = right.desired_vx = right.desired_vy = 0.0
    left.x = -sv.REF_W / 4
    left.y = sv.REF_U
    left.vx = left.vy = left.desired_vx = left.desired_vy = 0.0

    # Easy drills begin close and slow. Hard drills include center-to-corner,
    # faster, and lower trajectories that more closely resemble baseline play.
    x_span = 1.4 + 3.5 * p
    ball.x = float(np.clip(right.x - rng.uniform(0.7, x_span), min_x - 0.4, max_x))
    ball.y = float(rng.uniform(5.0 - 0.8 * p, 10.5 + 1.2 * p))
    ball.vx = float(rng.uniform(5.0 + 5.0 * p, 10.0 + 8.0 * p))
    ball.vy = float(rng.uniform(-9.0 - 4.0 * p, 1.0 + 2.0 * (1.0 - p)))
    ball.prev_x = ball.x
    ball.prev_y = ball.y
    game.delayScreen.life = 0
    game.agent_left.updateState(game.ball, game.agent_right)
    game.agent_right.updateState(game.ball, game.agent_left)


def _behavior_descriptor(states, actions, rewards, score: float, steps: int) -> Tuple[np.ndarray, Dict[str, float]]:
    if not states:
        desc = np.zeros(DESCRIPTOR_DIM, dtype=np.float32)
        return desc, {
            "action_entropy": 0.0,
            "contact_proxy": 0.0,
            "min_ball_dist": 9.0,
            "return_fraction": 0.0,
            "return_events": 0.0,
            "clear_fraction": 0.0,
            "left_clear_depth": 0.0,
            "approach_score": 0.0,
            "rally_length": 0.0,
        }
    s = np.asarray(states, dtype=np.float32)
    a = np.asarray(actions, dtype=np.int8)
    dists = np.linalg.norm(s[:, [0, 1]] - s[:, [4, 5]], axis=1)
    close = dists < 0.34
    contact_proxy = float(np.exp(-3.0 * dists).mean())
    return_fraction = float(((s[:, 6] < -0.02) & close).mean())
    if len(s) > 1:
        pair_close = close[1:] | close[:-1]
        return_events = float(((s[:-1, 6] > 0.015) & (s[1:, 6] < -0.015) & pair_close).sum())
    else:
        return_events = 0.0
    clear_fraction = float(((s[:, 4] < -0.05) & (s[:, 6] < -0.005)).mean())
    left_clear_depth = float(max(0.0, -float(np.min(s[:, 4]))))
    target = np.clip(s[:, 4] + 0.09 * s[:, 6], 0.18, 2.2)
    relevant = (s[:, 4] > 0.0) | (s[:, 6] > 0.0)
    if relevant.any():
        desired_dir = np.sign(target[relevant] - s[relevant, 0])
        approach_score = float(np.maximum(0.0, desired_dir * s[relevant, 2]).mean())
    else:
        approach_score = 0.0
    action_summary = summarize_actions(a.tolist())
    action_entropy = float(action_summary.get("action_entropy", 0.0))
    switch_rate = float(action_summary.get("action_switch_rate", 0.0))
    desc = np.asarray(
        [
            float(s[:, 0].mean()),
            float(s[:, 0].std()),
            float(s[:, 4].mean()),
            float(s[:, 6].mean()),
            float(np.min(dists)),
            contact_proxy,
            return_fraction,
            min(1.0, return_events / 5.0),
            clear_fraction,
            min(1.0, left_clear_depth),
            action_entropy,
            switch_rate,
            min(1.0, steps / 3000.0),
            score / 5.0,
        ],
        dtype=np.float32,
    )
    metrics = {
        "action_entropy": action_entropy,
        "contact_proxy": contact_proxy,
        "min_ball_dist": float(np.min(dists)),
        "return_fraction": return_fraction,
        "return_events": return_events,
        "clear_fraction": clear_fraction,
        "left_clear_depth": left_clear_depth,
        "approach_score": approach_score,
        "rally_length": float(steps),
        "unique_actions": float(action_summary.get("unique_actions", 0)),
    }
    return desc, metrics


def _v2_fitness(score: float, steps: int, states, actions, rewards, route: str, reward_params=None) -> Tuple[float, np.ndarray, Dict[str, float]]:
    reward_params = reward_params or {}
    score_weight = float(reward_params.get("score_weight", 18.0))
    contact_weight = float(reward_params.get("contact_weight", 38.0))
    min_dist_weight = float(reward_params.get("min_dist_weight", 20.0))
    return_weight = float(reward_params.get("return_weight", 24.0))
    return_event_weight = float(reward_params.get("return_event_weight", 0.0))
    clear_weight = float(reward_params.get("clear_weight", 0.0))
    approach_weight = float(reward_params.get("approach_weight", 0.0))
    danger_penalty = float(reward_params.get("danger_penalty", 0.0))
    clear_depth_weight = float(reward_params.get("clear_depth_weight", 0.0))
    entropy_weight = float(reward_params.get("entropy_weight", 3.5))
    away_speed_weight = float(reward_params.get("away_speed_weight", 5.0))
    early_death_penalty = float(reward_params.get("early_death_penalty", 0.025))
    survival_step_weight = float(reward_params.get("survival_step_weight", 0.12))
    desc, metrics = _behavior_descriptor(states, actions, rewards, score, steps)
    s = np.asarray(states, dtype=np.float32) if states else np.zeros((0, 12), dtype=np.float32)
    dists = np.linalg.norm(s[:, [0, 1]] - s[:, [4, 5]], axis=1) if len(s) else np.asarray([9.0])
    close = dists < 0.34
    ball_our_side = s[:, 4] > 0.0 if len(s) else np.asarray([], dtype=bool)
    ball_coming = s[:, 6] > 0.0 if len(s) else np.asarray([], dtype=bool)

    if route in ("internal_survival", "coop_survival"):
        fitness = survival_step_weight * steps
        fitness += 4.0 * score
        fitness += 22.0 * metrics["contact_proxy"]
        fitness += 16.0 * max(0.0, 0.34 - metrics["min_ball_dist"])
        fitness += 24.0 * metrics["return_fraction"]
        fitness += 7.0 * metrics["return_events"]
        fitness += 18.0 * metrics["clear_fraction"]
        fitness += 10.0 * metrics["approach_score"]
        fitness += 2.5 * metrics["action_entropy"]
        if steps >= 2900:
            fitness += 90.0
        if score >= 0:
            fitness += 25.0
        if score > 0:
            fitness += 45.0
        if route == "coop_survival":
            fitness -= 5.0 * abs(score)
            if score == 0:
                fitness += 12.0
        if metrics["unique_actions"] <= 1:
            fitness -= 25.0
        if metrics["action_entropy"] < 0.05:
            fitness -= 15.0
        if steps < 700 and score < 0:
            fitness -= early_death_penalty * (700 - steps)
        return float(fitness), desc, metrics

    if route == "internal_attack":
        fitness = 0.08 * steps
        fitness += 120.0 * score
        fitness += 28.0 * metrics["contact_proxy"]
        fitness += 18.0 * max(0.0, 0.34 - metrics["min_ball_dist"])
        fitness += 70.0 * metrics["return_fraction"]
        fitness += 18.0 * metrics["return_events"]
        fitness += 30.0 * metrics["clear_fraction"]
        fitness += 12.0 * metrics["left_clear_depth"]
        fitness += 8.0 * metrics["action_entropy"]
        if steps >= 2900:
            fitness += 45.0
        if score == 0:
            fitness += 55.0
        elif score > 0:
            fitness += 190.0 + 65.0 * score
        else:
            fitness -= 95.0 * abs(score)
        if metrics["unique_actions"] <= 1:
            fitness -= 35.0
        if metrics["action_entropy"] < 0.05:
            fitness -= 25.0
        return float(fitness), desc, metrics

    fitness = score_weight * score
    fitness += 1.2 * sum(1 for r in rewards if r > 0)
    fitness -= 0.5 * sum(1 for r in rewards if r < 0)
    fitness += contact_weight * metrics["contact_proxy"]
    fitness += min_dist_weight * max(0.0, 0.34 - metrics["min_ball_dist"])
    fitness += return_weight * metrics["return_fraction"]
    fitness += return_event_weight * metrics["return_events"]
    fitness += clear_weight * metrics["clear_fraction"]
    fitness += clear_depth_weight * metrics["left_clear_depth"]
    fitness += approach_weight * metrics["approach_score"]
    fitness += entropy_weight * metrics["action_entropy"]
    fitness += 0.002 * steps

    if len(s):
        target = np.clip(s[:, 4] + 0.09 * s[:, 6], 0.18, 2.2)
        positioning = 1.0 - np.minimum(1.8, np.abs(s[:, 0] - target)) / 1.8
        relevant = ball_our_side | ball_coming
        if relevant.any():
            fitness += 7.0 * float(positioning[relevant].mean())
        if close.any():
            away_speed = np.maximum(0.0, -s[close, 6])
            fitness += away_speed_weight * float(away_speed.mean())
        if danger_penalty:
            danger = relevant & (dists > 0.55) & (s[:, 6] > 0.01)
            if danger.any():
                fitness -= danger_penalty * float(danger.mean())

    if score >= 0:
        fitness += 12.0
    if score > 0:
        fitness += 30.0
    if score <= -5 and steps < 650:
        fitness -= (650 - steps) * early_death_penalty
    if metrics["unique_actions"] <= 1:
        fitness -= 9.0
    if metrics["action_entropy"] < 0.05:
        fitness -= 4.0
    if route == "novelty_selfplay":
        fitness *= 0.75
    if route == "drill":
        fitness += 35.0 * metrics["return_events"]
        fitness += 65.0 * metrics["clear_fraction"]
        fitness += 45.0 * metrics["left_clear_depth"]
        fitness += 20.0 * max(0.0, 0.34 - metrics["min_ball_dist"])
        if score > 0:
            fitness += 40.0 * score
    return float(fitness), desc, metrics


def rollout_v2(
    genome,
    config,
    seed: int,
    route: str,
    progress: float = 1.0,
    opponent_genome=None,
    max_steps: Optional[int] = None,
    reward_params=None,
):
    rng = np.random.default_rng(seed)
    env = make_env(seed=seed)
    if max_steps is not None:
        env.t_limit = int(max_steps)
    net = make_network(genome, config)
    opponent_net = make_network(opponent_genome, config) if opponent_genome is not None else None
    if route == "coop_survival":
        opponent_net = net
    obs = reset_env(env, seed)
    done = False
    score = 0.0
    steps = 0
    states = []
    actions = []
    rewards = []
    delayed = []
    action_table = getattr(env, "action_table", None)
    action_mode = getattr(config, "action_mode", "binary")
    obs_mode = getattr(config, "obs_mode", "raw")
    if route == "drill":
        _setup_drill_state(env, rng, progress)
        obs = env.getObs()

    while not done:
        out = net.activate(encode_observation(obs, obs_mode))
        action = action_from_outputs(out, env.action_space, action_table, mode=action_mode)
        other_action = None
        if route == "curriculum":
            other_obs = env.game.agent_left.getObservation()
            other_action = _weak_baseline_action(env, other_obs, rng, progress, delayed)
        elif opponent_net is not None:
            other_obs = env.game.agent_left.getObservation()
            other_out = opponent_net.activate(encode_observation(other_obs, obs_mode))
            other_action = action_from_outputs(other_out, env.action_space, action_table, mode=action_mode)

        next_obs, reward, done, info = env.step(action, other_action)
        score += float(reward)
        rewards.append(float(reward))
        states.append(np.asarray(info["state"], dtype=np.float32).tolist())
        actions.append(np.asarray(action, dtype=np.int8).tolist())
        obs = next_obs
        steps += 1
        if route == "drill" and (abs(float(reward)) > 0.0 or steps >= (max_steps or 420)):
            done = True

    env.close()
    fitness, desc, metrics = _v2_fitness(score, steps, states, actions, rewards, route, reward_params)
    return {
        "score": float(score),
        "fitness": fitness,
        "steps": int(steps),
        "descriptor": desc,
        **metrics,
    }


def evaluate_genome_v2_task(args):
    if len(args) == 8:
        gid, genome, config, seeds, route, progress, opponent_genomes, max_steps = args
        reward_params = None
    else:
        gid, genome, config, seeds, route, progress, opponent_genomes, max_steps, reward_params = args
    results = []
    opponent_genomes = opponent_genomes or [None]
    weights = None
    if route == "interleaved_curriculum":
        if isinstance(progress, dict):
            levels = progress.get("levels", [0.0, 0.5, 0.9, 1.0])
            weights = progress.get("weights", [0.2, 0.25, 0.25, 0.3])
        else:
            levels = progress
            weights = [1.0 / max(1, len(levels))] * len(levels)
        weights = np.asarray(weights, dtype=np.float32)
        weights = weights / max(1e-8, float(weights.sum()))
        for i, seed in enumerate(seeds):
            for j, (level, weight) in enumerate(zip(levels, weights)):
                result = rollout_v2(genome, config, int(seed) + j * 100003, "curriculum", float(level), None, max_steps, reward_params)
                result["_weight"] = float(weight)
                results.append(result)
    elif route == "interleaved_drill":
        if isinstance(progress, dict):
            levels = progress.get("levels", [0.0, 0.35, 0.7, 1.0])
            weights = progress.get("weights", [0.2, 0.25, 0.25, 0.3])
        else:
            levels = progress
            weights = [1.0 / max(1, len(levels))] * len(levels)
        weights = np.asarray(weights, dtype=np.float32)
        weights = weights / max(1e-8, float(weights.sum()))
        for i, seed in enumerate(seeds):
            for j, (level, weight) in enumerate(zip(levels, weights)):
                result = rollout_v2(genome, config, int(seed) + j * 100003, "drill", float(level), None, max_steps, reward_params)
                result["_weight"] = float(weight)
                results.append(result)
    elif route == "interleaved_drill_internal":
        if isinstance(progress, dict):
            levels = progress.get("levels", [0.0, 0.35, 0.7, 1.0])
            weights = progress.get("weights", [0.2, 0.25, 0.25, 0.3])
            internal_weight = float(progress.get("internal_weight", 0.35))
        else:
            levels = progress
            weights = [1.0 / max(1, len(levels))] * len(levels)
            internal_weight = 0.35
        weights = np.asarray(weights, dtype=np.float32)
        weights = weights / max(1e-8, float(weights.sum()))
        drill_total = max(0.0, 1.0 - internal_weight)
        for i, seed in enumerate(seeds):
            for j, (level, weight) in enumerate(zip(levels, weights)):
                result = rollout_v2(genome, config, int(seed) + j * 100003, "drill", float(level), None, max_steps, reward_params)
                result["_weight"] = float(weight) * drill_total
                results.append(result)
            result = rollout_v2(genome, config, int(seed) + 900019, "direct", 1.0, None, None, reward_params)
            result["_weight"] = internal_weight
            results.append(result)
    else:
        for i, seed in enumerate(seeds):
            opponent = opponent_genomes[i % len(opponent_genomes)]
            results.append(rollout_v2(genome, config, int(seed), route, progress, opponent, max_steps, reward_params))
    descriptors = np.asarray([r["descriptor"] for r in results], dtype=np.float32)
    if weights is not None:
        expanded = np.asarray([r.get("_weight", 1.0) for r in results], dtype=np.float32)
        expanded = expanded / max(1e-8, float(expanded.sum()))
        fitness = float(np.sum([r["fitness"] * w for r, w in zip(results, expanded)]))
        mean_score = float(np.sum([r["score"] * w for r, w in zip(results, expanded)]))
        descriptor = np.sum(descriptors * expanded[:, None], axis=0)
    else:
        fitness = float(np.mean([r["fitness"] for r in results]))
        mean_score = float(np.mean([r["score"] for r in results]))
        descriptor = descriptors.mean(axis=0)
    scores = np.asarray([r["score"] for r in results], dtype=np.float32)
    out = {
        "gid": gid,
        "fitness": fitness,
        "mean_score": mean_score,
        "min_score": float(np.min(scores)) if len(scores) else 0.0,
        "max_score": float(np.max(scores)) if len(scores) else 0.0,
        "win_rate": float(np.mean(scores > 0.0)) if len(scores) else 0.0,
        "draw_win_rate": float(np.mean(scores >= 0.0)) if len(scores) else 0.0,
        "lose_rate": float(np.mean(scores < 0.0)) if len(scores) else 0.0,
        "mean_steps": float(np.mean([r["steps"] for r in results])),
        "descriptor": descriptor,
        "action_entropy": float(np.mean([r["action_entropy"] for r in results])),
        "contact_proxy": float(np.mean([r["contact_proxy"] for r in results])),
        "min_ball_dist": float(np.min([r["min_ball_dist"] for r in results])),
        "return_fraction": float(np.mean([r["return_fraction"] for r in results])),
        "return_events": float(np.mean([r["return_events"] for r in results])),
        "clear_fraction": float(np.mean([r["clear_fraction"] for r in results])),
        "left_clear_depth": float(np.mean([r["left_clear_depth"] for r in results])),
        "approach_score": float(np.mean([r["approach_score"] for r in results])),
    }
    return out


def robust_internal_task(args):
    if len(args) == 4:
        gid, genome, config, seeds = args
        reward_params = None
    else:
        gid, genome, config, seeds, reward_params = args
    result = evaluate_genome_v2_task((gid, genome, config, seeds, "direct", 1.0, [None], None, reward_params))
    return result


def novelty_scores(descriptors: Dict[int, np.ndarray], archive: Sequence[np.ndarray], k: int = 10) -> Dict[int, float]:
    keys = list(descriptors)
    all_archive = [np.asarray(v, dtype=np.float32) for v in archive]
    scores = {}
    for key in keys:
        base = np.asarray(descriptors[key], dtype=np.float32)
        dists = []
        for other_key in keys:
            if other_key != key:
                dists.append(float(np.linalg.norm(base - descriptors[other_key])))
        for item in all_archive:
            dists.append(float(np.linalg.norm(base - item)))
        if not dists:
            scores[key] = 0.0
        else:
            scores[key] = float(np.mean(sorted(dists)[: min(k, len(dists))]))
    return scores


def write_v2_diagnosis(run_dir: Path, final_eval: Dict[str, object], route: str) -> None:
    history = run_dir / "history.csv"
    notes = [f"# {route} Diagnosis", ""]
    notes.append(f"- Final mean score: `{final_eval.get('mean_score')}`.")
    notes.append(f"- Win rate: `{final_eval.get('win_rate')}`, draw/win rate: `{final_eval.get('draw_win_rate')}`.")
    notes.append(f"- Nodes: `{final_eval.get('nodes')}`, enabled connections: `{final_eval.get('enabled_connections')}`.")
    notes.append(f"- Activation counts: `{final_eval.get('activation_counts')}`.")
    if history.exists():
        rows = list(csv.DictReader(history.open(encoding="utf-8")))
        if rows:
            first, last = rows[0], rows[-1]
            notes.append(f"- Species count changed from `{first.get('species_count')}` to `{last.get('species_count')}`.")
            notes.append(f"- Mean nodes changed from `{first.get('mean_nodes')}` to `{last.get('mean_nodes')}`.")
            notes.append(f"- Mean enabled connections changed from `{first.get('mean_enabled_connections')}` to `{last.get('mean_enabled_connections')}`.")
            notes.append(f"- Last logged robust mean score: `{last.get('best_robust_mean_score')}`.")
            notes.append(f"- Last logged best action entropy: `{last.get('best_action_entropy')}`.")
            if last.get("species_count") == "1":
                notes.append("- Species diversity is low; next iteration should lower compatibility threshold pressure or adjust coefficients dynamically.")
            if float(last.get("best_action_entropy") or 0.0) < 0.08:
                notes.append("- Action entropy is still low; increase anti-constant penalty and novelty/action entropy weight.")
    if float(final_eval.get("mean_score", -5.0)) <= -4.8:
        notes.append("- Still near all-loss behavior. Next run should lean harder into curriculum/novelty and contact-return shaping.")
    elif float(final_eval.get("mean_score", -5.0)) < 0:
        notes.append("- Score improved but not passing; continue longer training and robust champion selection.")
    else:
        notes.append("- Mean score is positive; expand seed audit and produce final report artifacts.")
    (run_dir / "diagnosis.md").write_text("\n".join(notes) + "\n", encoding="utf-8")
