"""Rollouts and evaluation for NEAT SlimeVolley policies."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np

from env_utils import action_from_outputs, encode_observation, make_env, reset_env, summarize_actions
from neat_utils import genome_stats, make_network
from reward_utils import (
    RewardWeights,
    action_diversity_penalty,
    behavior_metrics,
    complexity_penalty,
    shaping_from_transition,
    terminal_bonus,
)


def rollout_genome(
    genome,
    config,
    seed: int,
    dense: bool = True,
    opponent=None,
    max_steps: Optional[int] = None,
    collect_frames: bool = False,
):
    env = make_env(seed=seed)
    if max_steps is not None:
        env.t_limit = int(max_steps)
    net = make_network(genome, config)
    obs = reset_env(env, seed)
    done = False
    total_score = 0.0
    fitness = 0.0
    steps = 0
    actions = []
    states = []
    frames = []
    weights = RewardWeights()
    action_table = getattr(env, "action_table", None)
    action_mode = getattr(config, "action_mode", "binary")
    obs_mode = getattr(config, "obs_mode", "raw")

    while not done:
        if collect_frames:
            try:
                frames.append(env.render(mode="state"))
            except Exception:
                frames.append(env.render(mode="rgb_array"))
        out = net.activate(encode_observation(obs, obs_mode))
        action = action_from_outputs(out, env.action_space, action_table, mode=action_mode)
        other_action = None
        if opponent is not None:
            other_obs = env.game.agent_left.getObservation()
            other_out = opponent.activate(encode_observation(other_obs, obs_mode))
            other_action = action_from_outputs(other_out, env.action_space, action_table, mode=action_mode)
        next_obs, reward, done, info = env.step(action, other_action)
        total_score += float(reward)
        if dense:
            fitness += shaping_from_transition(obs, next_obs, float(reward), done, weights)
        actions.append(np.asarray(action, dtype=np.int8).tolist())
        states.append(np.asarray(info["state"], dtype=np.float32).tolist())
        obs = next_obs
        steps += 1

    if collect_frames:
        try:
            frames.append(env.render(mode="state"))
        except Exception:
            frames.append(env.render(mode="rgb_array"))
    env.close()
    summary = summarize_actions(actions)
    stats = genome_stats(genome)
    if dense:
        fitness += terminal_bonus(total_score, weights)
        fitness += action_diversity_penalty(summary, weights)
        fitness += complexity_penalty(stats["nodes"], stats["enabled_connections"], weights)
    else:
        fitness = total_score
    metrics = behavior_metrics(states, actions)
    return {
        "score": float(total_score),
        "fitness": float(fitness),
        "steps": int(steps),
        "actions": summary,
        "behavior": metrics,
        "frames": frames,
    }


def evaluate_genome(genome, config, seeds: Sequence[int], dense: bool = False, opponent=None, max_steps=None) -> Dict[str, object]:
    rows = [rollout_genome(genome, config, int(seed), dense=dense, opponent=opponent, max_steps=max_steps) for seed in seeds]
    scores = np.asarray([r["score"] for r in rows], dtype=np.float32)
    steps = np.asarray([r["steps"] for r in rows], dtype=np.float32)
    wins = scores > 0
    draw_wins = scores >= 0
    stats = genome_stats(genome)
    return {
        "episodes": int(len(rows)),
        "mean_score": float(scores.mean()) if len(scores) else 0.0,
        "std_score": float(scores.std()) if len(scores) else 0.0,
        "min_score": float(scores.min()) if len(scores) else 0.0,
        "max_score": float(scores.max()) if len(scores) else 0.0,
        "win_rate": float(wins.mean()) if len(scores) else 0.0,
        "draw_win_rate": float(draw_wins.mean()) if len(scores) else 0.0,
        "lose_rate": float((scores < 0).mean()) if len(scores) else 0.0,
        "mean_steps": float(steps.mean()) if len(steps) else 0.0,
        "losing_seeds": [int(seed) for seed, score in zip(seeds, scores) if score < 0],
        **stats,
    }


def assign_direct_fitness(genomes, config, base_seed: int, episodes: int, dense: bool = True, top_k: int = 4):
    for genome_id, genome in genomes:
        seeds = [base_seed + genome_id * 997 + i for i in range(episodes)]
        vals = [rollout_genome(genome, config, seed, dense=dense)["fitness"] for seed in seeds]
        genome.fitness = float(np.mean(vals))

    if top_k > 0:
        ranked = sorted(genomes, key=lambda item: item[1].fitness, reverse=True)[:top_k]
        for genome_id, genome in ranked:
            seeds = [base_seed + 100000 + genome_id * 193 + i for i in range(max(3, episodes * 2))]
            robust = evaluate_genome(genome, config, seeds, dense=True)
            genome.fitness = 0.65 * genome.fitness + 0.35 * float(robust["mean_score"]) * 10.0


def assign_selfplay_fitness(genomes, config, base_seed: int, episodes: int, champion_pool):
    nets = {gid: make_network(genome, config) for gid, genome in genomes}
    for gid, genome in genomes:
        opponents = []
        if champion_pool:
            opponents.extend(champion_pool[-3:])
        other_ids = [oid for oid, _ in genomes if oid != gid]
        opponents.extend(nets[oid] for oid in other_ids[: min(3, len(other_ids))])
        scores = []
        for i, opponent in enumerate(opponents[: max(1, episodes)]):
            result = rollout_genome(genome, config, base_seed + gid * 131 + i, dense=True, opponent=opponent)
            scores.append(result["fitness"])
        probe = evaluate_genome(genome, config, [base_seed + 9000 + gid], dense=True)
        genome.fitness = float(np.mean(scores) if scores else 0.0) + 0.35 * float(probe["mean_score"]) * 10.0


def assign_curriculum_fitness(genomes, config, base_seed: int, episodes: int):
    for gid, genome in genomes:
        vals = []
        for i in range(episodes):
            max_steps = 900 + 300 * min(4, i)
            vals.append(rollout_genome(genome, config, base_seed + gid * 151 + i, dense=True, max_steps=max_steps)["fitness"])
        probe = evaluate_genome(genome, config, [base_seed + 7000 + gid, base_seed + 7100 + gid], dense=True)
        genome.fitness = float(np.mean(vals)) + 0.25 * float(probe["mean_score"]) * 10.0
