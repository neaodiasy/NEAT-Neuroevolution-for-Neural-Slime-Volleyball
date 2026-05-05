#!/usr/bin/env python
"""Steady-state tournament self-play for NEAT SlimeVolley.

This route borrows the training loop from SlimeVolley's official GA
self-play example: random agents play head-to-head, the loser is replaced by
a mutated copy of the winner, and a record-holder lineage is periodically
probed against the full internal AI. The controllers remain from-scratch NEAT
genomes; no GA policy weights or demonstrations are loaded.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import pickle
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("GYM_DISABLE_WARNINGS", "1")

import neat
import numpy as np

from env_utils import action_from_outputs, encode_observation, inspect_env, make_env, reset_env, save_json, set_global_seed, summarize_actions
from eval_utils import evaluate_genome
from neat_utils import genome_stats, load_config, resolve_config, save_genome
from visualization_utils import draw_genome, plot_final_activation


def _make_initial_population(config, seed: int) -> Dict[int, neat.DefaultGenome]:
    # Let neat-python initialize its reproduction object and innovation tracker.
    # Manual DefaultGenome.configure_new() misses this for partial_direct configs.
    neat_population = neat.Population(config, seed=seed)
    population = dict(neat_population.population)
    for genome in population.values():
        genome.fitness = 0.0
    return population


def _net_action(net, obs, action_space, action_table, action_mode: str, obs_mode: str):
    out = net.activate(encode_observation(obs, obs_mode))
    return action_from_outputs(out, action_space, action_table, mode=action_mode)


def tournament_match_task(args):
    right_key, right_genome, left_key, left_genome, config, seed, max_steps = args
    env = make_env(seed=seed)
    if max_steps:
        env.t_limit = int(max_steps)
    right_net = neat.nn.FeedForwardNetwork.create(right_genome, config)
    left_net = neat.nn.FeedForwardNetwork.create(left_genome, config)
    action_mode = getattr(config, "action_mode", "binary")
    obs_mode = getattr(config, "obs_mode", "raw")
    obs_right = reset_env(env, seed)
    obs_left = env.game.agent_left.getObservation()
    action_table = getattr(env, "action_table", None)
    done = False
    score = 0.0
    steps = 0
    right_actions = []
    left_actions = []
    while not done:
        right_action = _net_action(right_net, obs_right, env.action_space, action_table, action_mode, obs_mode)
        left_action = _net_action(left_net, obs_left, env.action_space, action_table, action_mode, obs_mode)
        obs_right, reward, done, info = env.step(right_action, left_action)
        obs_left = info.get("otherObs", env.game.agent_left.getObservation())
        score += float(reward)
        steps += 1
        right_actions.append(np.asarray(right_action, dtype=np.int8).tolist())
        left_actions.append(np.asarray(left_action, dtype=np.int8).tolist())
    env.close()
    return {
        "right_key": int(right_key),
        "left_key": int(left_key),
        "score": float(score),
        "steps": int(steps),
        "right_actions": summarize_actions(right_actions),
        "left_actions": summarize_actions(left_actions),
    }


def _run_tasks(tasks, executor=None):
    if executor is None:
        return [tournament_match_task(task) for task in tasks]
    return list(executor.map(tournament_match_task, tasks))


def _clone_mutate(winner, loser_key: int, config, mutation_passes: int):
    child = copy.deepcopy(winner)
    child.key = int(loser_key)
    child.fitness = None
    child.v2_robust_mean_score = None
    for _ in range(max(1, mutation_passes)):
        child.mutate(config.genome_config)
    return child


def _estimate_species_count(population: Dict[int, neat.DefaultGenome], config, sample_limit: int = 256) -> int:
    genomes = list(population.values())
    if len(genomes) > sample_limit:
        genomes = random.sample(genomes, sample_limit)
    threshold = float(config.species_set_config.compatibility_threshold)
    reps = []
    for genome in genomes:
        if not any(genome.distance(rep, config.genome_config) < threshold for rep in reps):
            reps.append(genome)
    return len(reps)


def _activation_counts(population: Dict[int, neat.DefaultGenome]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for genome in population.values():
        for name, value in genome_stats(genome)["activation_counts"].items():
            counts[name] = counts.get(name, 0) + int(value)
    return dict(sorted(counts.items()))


def _top_lineage_keys(lineage: Dict[int, int], k: int) -> List[int]:
    return [key for key, _ in sorted(lineage.items(), key=lambda item: item[1], reverse=True)[:k]]


def _evaluate_candidates(population, config, keys: Sequence[int], seed: int, episodes: int) -> List[Dict[str, object]]:
    rows = []
    for rank, key in enumerate(keys):
        seeds = [seed + rank * 10000 + i for i in range(episodes)]
        result = evaluate_genome(population[key], config, seeds, dense=False)
        result["key"] = int(key)
        rows.append(result)
    return rows


def _write_history(path: Path, row: Dict[str, object]) -> None:
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def _plot_tournament_history(history_path: Path, out_path: Path) -> None:
    import csv

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with history_path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return
    x = [int(r["tournaments"]) for r in rows]
    fig, ax = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    ax[0].plot(x, [float(r["best_internal_mean"]) for r in rows], label="best internal mean")
    ax[0].plot(x, [float(r["record_internal_mean"]) for r in rows], label="record internal mean")
    ax[0].axhline(0.0, color="black", linewidth=0.8)
    ax[0].set_ylabel("score vs internal")
    ax[0].legend()
    ax[1].plot(x, [float(r["record_lineage"]) for r in rows], label="record lineage")
    ax[1].plot(x, [float(r["species_count"]) for r in rows], label="species count")
    ax[1].set_xlabel("self-play tournaments")
    ax[1].legend()
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--config", default=str(ROOT / "configs" / "neat_tournament_selfplay.cfg"))
    parser.add_argument("--pop-size", type=int, default=256)
    parser.add_argument("--tournaments", type=int, default=50000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=5000)
    parser.add_argument("--max-steps", type=int, default=3000)
    parser.add_argument("--mutation-passes", type=int, default=1)
    parser.add_argument("--probe-interval", type=int, default=1000)
    parser.add_argument("--probe-top-k", type=int, default=8)
    parser.add_argument("--probe-episodes", type=int, default=12)
    parser.add_argument("--final-eval-episodes", type=int, default=100)
    parser.add_argument("--checkpoint-interval", type=int, default=10000)
    parser.add_argument("--resume", default=None, help="Resume from a tournament checkpoint pickle.")
    parser.add_argument("--action-mode", choices=["binary", "table"], default="binary")
    parser.add_argument("--obs-mode", choices=["raw", "augmented"], default="raw")
    args = parser.parse_args()

    set_global_seed(args.seed)
    random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    spec = inspect_env(args.seed)
    run_name = args.run_name or f"tournament_selfplay_{time.strftime('%Y%m%d_%H%M%S')}"
    run_dir = ROOT / "outputs" / "runs" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    output_dim = len(spec.action_table or []) if args.action_mode == "table" and spec.action_table else spec.action_dim
    input_dim = len(encode_observation(np.zeros(spec.observation_dim, dtype=np.float32), args.obs_mode))
    resolved = resolve_config(
        Path(args.config),
        run_dir / "resolved_neat.cfg",
        input_dim,
        output_dim,
        replacements={"POP_SIZE": args.pop_size},
    )
    config = load_config(resolved)
    config.action_mode = args.action_mode
    config.obs_mode = args.obs_mode
    save_json(run_dir / "command.json", vars(args))
    save_json(run_dir / "env_spec.json", spec.__dict__)
    (run_dir / "notes.md").write_text(
        "# Tournament NEAT Notes\n\n"
        "This run uses from-scratch NEAT genomes inside a steady-state random tournament loop. "
        "The loop is inspired by SlimeVolleyGym's documented GA self-play training, but it does not load GA weights, "
        "teacher actions, demonstrations, or converted policies. Full internal-AI probes are used only for selection "
        "of the saved champion and transfer diagnostics.\n",
        encoding="utf-8",
    )

    history_path = run_dir / "history.csv"
    best_internal = {"key": None, "mean_score": -999.0, "result": None, "genome": None, "tournaments": 0}
    tournaments_done = 0
    batch_index = 0
    if args.resume:
        with Path(args.resume).open("rb") as f:
            state = pickle.load(f)
        population = state["population"]
        lineage = state["lineage"]
        wins = state.get("wins", {key: 0 for key in population})
        losses = state.get("losses", {key: 0 for key in population})
        tournaments_done = int(state.get("tournaments_done", 0))
        batch_index = int(state.get("batch_index", 0))
        best_internal = state.get("best_internal", best_internal)
        if state.get("config") is not None:
            config = state["config"]
        if not hasattr(config, "action_mode"):
            config.action_mode = args.action_mode
        if not hasattr(config, "obs_mode"):
            config.obs_mode = args.obs_mode
    else:
        population = _make_initial_population(config, args.seed)
        lineage = {key: 0 for key in population}
        wins = {key: 0 for key in population}
        losses = {key: 0 for key in population}

    executor = ProcessPoolExecutor(max_workers=args.workers) if args.workers > 1 else None
    try:
        while tournaments_done < args.tournaments:
            keys = list(population.keys())
            rng.shuffle(keys)
            pair_count = min(args.batch_size, len(keys) // 2, args.tournaments - tournaments_done)
            pairs = [(int(keys[2 * i]), int(keys[2 * i + 1])) for i in range(pair_count)]
            tasks = [
                (
                    right,
                    population[right],
                    left,
                    population[left],
                    config,
                    int(args.seed + 1000000 + tournaments_done + i),
                    args.max_steps,
                )
                for i, (right, left) in enumerate(pairs)
            ]
            results = _run_tasks(tasks, executor)
            batch_scores = []
            batch_steps = []
            batch_draws = 0
            for result in results:
                right = int(result["right_key"])
                left = int(result["left_key"])
                score = float(result["score"])
                batch_scores.append(score)
                batch_steps.append(int(result["steps"]))
                if score > 0:
                    winner, loser = right, left
                elif score < 0:
                    winner, loser = left, right
                else:
                    batch_draws += 1
                    winner, loser = (right, left) if lineage[right] >= lineage[left] else (left, right)

                wins[winner] = wins.get(winner, 0) + 1
                losses[loser] = losses.get(loser, 0) + 1
                parent_lineage = lineage.get(winner, 0)
                lineage[winner] = parent_lineage + 1
                population[loser] = _clone_mutate(population[winner], loser, config, args.mutation_passes)
                lineage[loser] = parent_lineage
                wins[loser] = 0
                losses[loser] = 0

            tournaments_done += pair_count
            batch_index += 1

            should_probe = tournaments_done == pair_count or tournaments_done % args.probe_interval < pair_count or tournaments_done >= args.tournaments
            if should_probe:
                top_keys = _top_lineage_keys(lineage, args.probe_top_k)
                eval_rows = _evaluate_candidates(population, config, top_keys, args.seed + 2000000 + tournaments_done, args.probe_episodes)
                eval_rows.sort(key=lambda row: (float(row["mean_score"]), float(row["max_score"])), reverse=True)
                current_best = eval_rows[0]
                if float(current_best["mean_score"]) > float(best_internal["mean_score"]):
                    best_internal = {
                        "key": int(current_best["key"]),
                        "mean_score": float(current_best["mean_score"]),
                        "result": current_best,
                        "genome": copy.deepcopy(population[int(current_best["key"])]),
                        "tournaments": tournaments_done,
                    }
                    save_genome(run_dir / "best_genome.pkl", best_internal["genome"], config)
                    save_json(run_dir / "best_probe.json", best_internal["result"])

                record_key = top_keys[0]
                record_eval = next((row for row in eval_rows if int(row["key"]) == int(record_key)), eval_rows[0])
                record_stats = genome_stats(population[record_key])
                row = {
                    "generation": batch_index,
                    "tournaments": tournaments_done,
                    "batch_mean_score": float(np.mean(batch_scores)) if batch_scores else 0.0,
                    "batch_draw_rate": float(batch_draws / max(1, len(results))),
                    "batch_mean_steps": float(np.mean(batch_steps)) if batch_steps else 0.0,
                    "record_key": int(record_key),
                    "record_lineage": int(lineage[record_key]),
                    "mean_lineage": float(np.mean(list(lineage.values()))),
                    "record_internal_mean": float(record_eval["mean_score"]),
                    "record_internal_draw_win": float(record_eval["draw_win_rate"]),
                    "best_internal_mean": float(best_internal["mean_score"]),
                    "best_internal_draw_win": float((best_internal["result"] or {}).get("draw_win_rate", 0.0)),
                    "species_count": int(_estimate_species_count(population, config)),
                    "nodes": record_stats["nodes"],
                    "enabled_connections": record_stats["enabled_connections"],
                    "activation_counts": str(record_stats["activation_counts"]),
                    "population_activation_counts": str(_activation_counts(population)),
                }
                _write_history(history_path, row)
                save_json(run_dir / "latest_probe.json", {"top_internal": eval_rows, "history_row": row})
                print(json.dumps(row, sort_keys=True), flush=True)

            if args.checkpoint_interval and tournaments_done % args.checkpoint_interval < pair_count:
                with (run_dir / f"checkpoint_{tournaments_done}.pkl").open("wb") as f:
                    pickle.dump(
                        {
                            "population": population,
                            "lineage": lineage,
                            "wins": wins,
                            "losses": losses,
                            "config": config,
                            "tournaments_done": tournaments_done,
                            "batch_index": batch_index,
                            "best_internal": best_internal,
                        },
                        f,
                    )
    finally:
        if executor is not None:
            executor.shutdown()

    champion = best_internal["genome"] or copy.deepcopy(population[_top_lineage_keys(lineage, 1)[0]])
    save_genome(run_dir / "best_genome.pkl", champion, config)
    final_seeds = list(range(args.seed, args.seed + args.final_eval_episodes))
    final_eval = evaluate_genome(champion, config, final_seeds, dense=False)
    save_json(run_dir / f"final_eval_{args.final_eval_episodes}.json", final_eval)
    (run_dir / "diagnosis.md").write_text(
        "# Tournament Self-Play Diagnosis\n\n"
        f"- Tournaments: `{tournaments_done}`\n"
        f"- Best probe mean vs full internal: `{best_internal['mean_score']}` at tournament `{best_internal['tournaments']}`\n"
        f"- Final evaluation mean score: `{final_eval['mean_score']}`\n"
        f"- Final draw/win rate: `{final_eval['draw_win_rate']}`\n"
        f"- Notes: this is still from-scratch NEAT tournament self-play; no GA weights or demonstrations were used.\n",
        encoding="utf-8",
    )

    fig_root = ROOT / "outputs" / "figures"
    draw_genome(champion, config, fig_root / f"{run_name}_network.png")
    plot_final_activation(champion, fig_root / f"{run_name}_activation_counts.png")
    _plot_tournament_history(history_path, fig_root / f"{run_name}_tournament_curves.png")

    print("RUN_DIR", run_dir)
    print("BEST_PROBE", json.dumps(best_internal["result"], indent=2, sort_keys=True))
    print("FINAL_EVAL", json.dumps(final_eval, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
