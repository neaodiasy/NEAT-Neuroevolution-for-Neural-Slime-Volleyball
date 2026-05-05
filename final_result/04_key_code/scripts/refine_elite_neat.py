#!/usr/bin/env python
"""Elite mutation refinement for already-promising NEAT genomes.

This is a from-scratch NEAT genome refinement loop: it does not load GA
weights or demonstrations. It starts from an existing NEAT genome or a fresh
NEAT population, evaluates every candidate against the full internal AI, keeps
robust elites, and fills the next generation with mutated elite copies.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import neat
import numpy as np

from env_utils import encode_observation, inspect_env, save_json, set_global_seed
from eval_utils import evaluate_genome
from neat_utils import genome_stats, load_config, load_genome, resolve_config, save_genome
from v2_training_utils import evaluate_genome_v2_task, novelty_scores
from visualization_utils import draw_genome, plot_final_activation, plot_history


def _reward_params(args):
    return {
        "score_weight": args.score_weight,
        "contact_weight": args.contact_weight,
        "min_dist_weight": args.min_dist_weight,
        "return_weight": args.return_weight,
        "return_event_weight": args.return_event_weight,
        "clear_weight": args.clear_weight,
        "approach_weight": args.approach_weight,
        "entropy_weight": args.entropy_weight,
        "early_death_penalty": args.early_death_penalty,
        "survival_step_weight": args.survival_step_weight,
    }


def _run_tasks(tasks, workers):
    if workers <= 1:
        return [evaluate_genome_v2_task(task) for task in tasks]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(evaluate_genome_v2_task, tasks))


def _append_csv(path: Path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def _jsonable_result(result):
    clean = {}
    for key, value in result.items():
        if key == "descriptor":
            clean[key] = np.asarray(value, dtype=float).round(6).tolist()
        elif isinstance(value, np.ndarray):
            clean[key] = value.tolist()
        elif isinstance(value, (np.floating, np.integer)):
            clean[key] = value.item()
        else:
            clean[key] = value
    return clean


def _load_seed_pool(path):
    if not path:
        return []
    import csv

    p = Path(path)
    if p.suffix == ".csv":
        seeds = []
        with p.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                score = float(row.get("score", 0.0))
                if score < 0:
                    seeds.append(int(row["seed"]))
        return seeds
    return [int(x.strip()) for x in p.read_text(encoding="utf-8").replace(",", "\n").splitlines() if x.strip()]


def _mixed_seeds(args, hard_seeds, generation: int, item_index: int, count: int, offset: int, ratio: float):
    hard_count = min(len(hard_seeds), int(round(count * max(0.0, min(1.0, ratio)))))
    seeds = []
    if hard_count:
        start = (generation * 37 + item_index * 11 + offset) % len(hard_seeds)
        seeds.extend(hard_seeds[(start + i) % len(hard_seeds)] for i in range(hard_count))
    random_count = max(0, count - len(seeds))
    seeds.extend(args.seed + offset + generation * 100000 + item_index * 997 + i for i in range(random_count))
    return [int(s) for s in seeds]


def _fresh_population(config, pop_size, seed):
    random.seed(seed)
    pop = neat.Population(config, seed=seed)
    genomes = []
    for key, genome in list(pop.population.items())[:pop_size]:
        genome.key = key
        genomes.append(genome)
    return genomes


def _mutated_child(parent, key, config, mutation_passes):
    child = copy.deepcopy(parent)
    child.key = int(key)
    child.fitness = None
    for _ in range(max(1, mutation_passes)):
        child.mutate(config.genome_config)
    return child


def _population_activation_counts(population):
    counts = {}
    for genome in population:
        for name, val in genome_stats(genome)["activation_counts"].items():
            counts[name] = counts.get(name, 0) + int(val)
    return dict(sorted(counts.items()))


def _league_metric(result, args):
    return float(
        result.get("mean_score", 0.0)
        + args.league_win_bonus * result.get("win_rate", 0.0)
        + args.league_draw_win_bonus * result.get("draw_win_rate", 0.0)
        - args.league_lose_penalty * result.get("lose_rate", 0.0)
    )


def _selection_metric(result, args):
    mean_score = float(result.get("mean_score", 0.0))
    if args.validation_selection_mode == "mean_score":
        return mean_score
    lose_rate = float(result.get("lose_rate", 0.0))
    draw_win_rate = float(result.get("draw_win_rate", 0.0))
    win_rate = float(result.get("win_rate", 0.0))
    metric = mean_score
    metric -= args.lose_rate_penalty * lose_rate
    metric += args.draw_win_bonus * draw_win_rate
    metric += args.win_rate_bonus * win_rate
    if draw_win_rate < args.min_draw_win_rate:
        metric -= args.draw_win_violation_penalty * (args.min_draw_win_rate - draw_win_rate)
    if lose_rate > args.max_lose_rate:
        metric -= args.lose_rate_violation_penalty * (lose_rate - args.max_lose_rate)
    if args.validation_selection_mode == "balanced" and win_rate < args.min_win_rate:
        metric -= args.win_rate_violation_penalty * (args.min_win_rate - win_rate)
    return float(metric)


def _paired_selection_metric(candidate, parent, args):
    """Score candidate improvement over the parent on the same seeds."""
    cand_metric = _selection_metric(candidate, args)
    parent_metric = _selection_metric(parent, args)
    mean_delta = float(candidate.get("mean_score", 0.0) - parent.get("mean_score", 0.0))
    win_delta = float(candidate.get("win_rate", 0.0) - parent.get("win_rate", 0.0))
    draw_win_delta = float(candidate.get("draw_win_rate", 0.0) - parent.get("draw_win_rate", 0.0))
    lose_delta = float(candidate.get("lose_rate", 0.0) - parent.get("lose_rate", 0.0))
    metric = cand_metric - parent_metric
    metric += args.paired_mean_delta_weight * mean_delta
    metric += args.paired_win_delta_bonus * win_delta
    metric += args.paired_draw_win_delta_bonus * draw_win_delta
    metric -= args.paired_lose_delta_penalty * max(0.0, lose_delta)
    return float(metric)


def _paired_gate(candidate, parent, args):
    mean_delta = float(candidate.get("mean_score", 0.0) - parent.get("mean_score", 0.0))
    win_delta = float(candidate.get("win_rate", 0.0) - parent.get("win_rate", 0.0))
    draw_win_delta = float(candidate.get("draw_win_rate", 0.0) - parent.get("draw_win_rate", 0.0))
    lose_delta = float(candidate.get("lose_rate", 0.0) - parent.get("lose_rate", 0.0))
    return (
        mean_delta >= args.paired_min_mean_delta
        and win_delta >= args.paired_min_win_delta
        and draw_win_delta >= args.paired_min_draw_win_delta
        and lose_delta <= args.paired_max_lose_delta
    )


def _paired_payload(candidate, parent, metric, passed):
    payload = _jsonable_result(candidate)
    payload["selection_metric"] = float(metric)
    payload["paired_parent"] = _jsonable_result(parent)
    payload["paired_passed_gate"] = bool(passed)
    payload["paired_mean_delta"] = float(candidate.get("mean_score", 0.0) - parent.get("mean_score", 0.0))
    payload["paired_win_delta"] = float(candidate.get("win_rate", 0.0) - parent.get("win_rate", 0.0))
    payload["paired_draw_win_delta"] = float(candidate.get("draw_win_rate", 0.0) - parent.get("draw_win_rate", 0.0))
    payload["paired_lose_delta"] = float(candidate.get("lose_rate", 0.0) - parent.get("lose_rate", 0.0))
    return payload


def _aggregate_results(results, gid):
    """Aggregate repeated evaluations of the same genome over seed buckets."""
    if not results:
        return {"gid": gid}
    out = {"gid": gid}
    numeric_keys = sorted(
        {
            key
            for result in results
            for key, value in result.items()
            if key != "gid" and isinstance(value, (int, float, np.integer, np.floating))
        }
    )
    for key in numeric_keys:
        vals = [float(result[key]) for result in results if key in result]
        if key == "episodes":
            out[key] = int(sum(vals))
        elif key == "min_score":
            out[key] = float(min(vals))
        elif key == "max_score":
            out[key] = float(max(vals))
        else:
            out[key] = float(np.mean(vals))
    descriptors = [np.asarray(result["descriptor"], dtype=np.float32) for result in results if "descriptor" in result]
    if descriptors:
        out["descriptor"] = np.mean(np.stack(descriptors, axis=0), axis=0)
    out["bucket_results"] = [_jsonable_result(result) for result in results]
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--start-genome", default=None)
    parser.add_argument("--config", default=str(ROOT / "configs" / "neat_survival_v3.cfg"))
    parser.add_argument("--generations", type=int, default=80)
    parser.add_argument("--pop-size", type=int, default=192)
    parser.add_argument("--elite-size", type=int, default=24)
    parser.add_argument("--score-elite-size", type=int, default=8)
    parser.add_argument("--fresh-fraction", type=float, default=0.05)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--episodes", type=int, default=8)
    parser.add_argument("--validation-top-k", type=int, default=16)
    parser.add_argument("--validation-episodes", type=int, default=32)
    parser.add_argument("--final-eval-episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=12000)
    parser.add_argument("--mutation-passes", type=int, default=1)
    parser.add_argument("--score-weight-selection", type=float, default=32.0)
    parser.add_argument("--novelty-weight", type=float, default=3.0)
    parser.add_argument("--survival-step-weight", type=float, default=0.18)
    parser.add_argument("--score-weight", type=float, default=18.0)
    parser.add_argument("--contact-weight", type=float, default=28.0)
    parser.add_argument("--min-dist-weight", type=float, default=18.0)
    parser.add_argument("--return-weight", type=float, default=32.0)
    parser.add_argument("--return-event-weight", type=float, default=10.0)
    parser.add_argument("--clear-weight", type=float, default=22.0)
    parser.add_argument("--approach-weight", type=float, default=14.0)
    parser.add_argument("--entropy-weight", type=float, default=6.0)
    parser.add_argument("--early-death-penalty", type=float, default=0.05)
    parser.add_argument("--action-mode", choices=["binary", "table"], default="binary")
    parser.add_argument("--obs-mode", choices=["raw", "augmented"], default="raw")
    parser.add_argument("--fitness-route", choices=["internal_survival", "internal_attack"], default="internal_survival")
    parser.add_argument("--hard-seeds-csv", default=None)
    parser.add_argument("--hard-seed-ratio", type=float, default=0.0)
    parser.add_argument("--validation-hard-ratio", type=float, default=0.0)
    parser.add_argument("--validation-selection-mode", choices=["mean_score", "draw_safe", "balanced"], default="mean_score")
    parser.add_argument("--max-lose-rate", type=float, default=0.12)
    parser.add_argument("--min-draw-win-rate", type=float, default=0.88)
    parser.add_argument("--min-win-rate", type=float, default=0.08)
    parser.add_argument("--lose-rate-penalty", type=float, default=1.5)
    parser.add_argument("--lose-rate-violation-penalty", type=float, default=5.0)
    parser.add_argument("--draw-win-bonus", type=float, default=0.15)
    parser.add_argument("--draw-win-violation-penalty", type=float, default=3.0)
    parser.add_argument("--win-rate-bonus", type=float, default=0.25)
    parser.add_argument("--win-rate-violation-penalty", type=float, default=4.0)
    parser.add_argument("--league-opponents", nargs="*", default=[], help="Optional NEAT genome paths used as auxiliary self-play/league opponents.")
    parser.add_argument("--league-episodes", type=int, default=0)
    parser.add_argument("--league-weight", type=float, default=0.0)
    parser.add_argument("--league-win-bonus", type=float, default=0.4)
    parser.add_argument("--league-draw-win-bonus", type=float, default=0.1)
    parser.add_argument("--league-lose-penalty", type=float, default=1.2)
    parser.add_argument("--parent-paired-validation", action="store_true")
    parser.add_argument("--parent-genome", default=None)
    parser.add_argument("--shared-validation-seeds", action="store_true")
    parser.add_argument("--validation-buckets", type=int, default=1)
    parser.add_argument("--paired-require-all-buckets", action="store_true")
    parser.add_argument("--paired-min-mean-delta", type=float, default=0.0)
    parser.add_argument("--paired-min-win-delta", type=float, default=-0.03)
    parser.add_argument("--paired-min-draw-win-delta", type=float, default=-0.02)
    parser.add_argument("--paired-max-lose-delta", type=float, default=0.0)
    parser.add_argument("--paired-mean-delta-weight", type=float, default=2.0)
    parser.add_argument("--paired-win-delta-bonus", type=float, default=2.0)
    parser.add_argument("--paired-draw-win-delta-bonus", type=float, default=1.0)
    parser.add_argument("--paired-lose-delta-penalty", type=float, default=12.0)
    args = parser.parse_args()

    set_global_seed(args.seed)
    rng = random.Random(args.seed)
    np_rng = np.random.default_rng(args.seed)
    spec = inspect_env(args.seed)
    run_name = args.run_name or f"elite_refine_{time.strftime('%Y%m%d_%H%M%S')}"
    run_dir = ROOT / "outputs" / "runs" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    start_genome = None
    loaded_config = None
    if args.start_genome:
        start_genome, loaded_config = load_genome(Path(args.start_genome))

    if loaded_config is not None:
        config = loaded_config
        stored_mode = getattr(config, "action_mode", "binary")
        stored_obs_mode = getattr(config, "obs_mode", "raw")
        if stored_mode != args.action_mode:
            expected_outputs = len(spec.action_table or []) if args.action_mode == "table" and spec.action_table else spec.action_dim
            if int(config.genome_config.num_outputs) != int(expected_outputs):
                raise ValueError(
                    f"start genome config has {config.genome_config.num_outputs} outputs/action_mode={stored_mode}; "
                    f"cannot refine it as action_mode={args.action_mode} with {expected_outputs} outputs"
                )
        expected_inputs = len(encode_observation(np.zeros(spec.observation_dim, dtype=np.float32), args.obs_mode))
        if stored_obs_mode != args.obs_mode and int(config.genome_config.num_inputs) != int(expected_inputs):
            raise ValueError(
                f"start genome config has {config.genome_config.num_inputs} inputs/obs_mode={stored_obs_mode}; "
                f"cannot refine it as obs_mode={args.obs_mode} with {expected_inputs} inputs"
            )
        config.action_mode = args.action_mode
        config.obs_mode = args.obs_mode
        (run_dir / "resolved_neat.cfg").write_text(Path(args.config).read_text(encoding="utf-8"), encoding="utf-8")
    else:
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
        neat.Population(config, seed=args.seed)  # initialize innovation tracker

    save_json(run_dir / "command.json", vars(args))
    save_json(run_dir / "env_spec.json", spec.__dict__)
    (run_dir / "notes.md").write_text(
        "# Elite Refinement NEAT\n\n"
        "Every candidate is a NEAT genome evaluated against the full internal AI. "
        "The loop keeps robust elites and mutates them; no GA weights or demonstrations are used.\n",
        encoding="utf-8",
    )

    population = []
    next_key = 0
    if start_genome is not None:
        base = copy.deepcopy(start_genome)
        base.key = next_key
        population.append(base)
        next_key += 1
        while len(population) < args.pop_size:
            population.append(_mutated_child(base, next_key, config, 1 + (len(population) % max(1, args.mutation_passes + 1))))
            next_key += 1
    else:
        population = _fresh_population(config, args.pop_size, args.seed)
        next_key = max(g.key for g in population) + 1

    parent_pair_genome = None
    if args.parent_paired_validation:
        if start_genome is None and not args.parent_genome:
            raise ValueError("--parent-paired-validation requires --start-genome or --parent-genome")
        parent_path = Path(args.parent_genome) if args.parent_genome else Path(args.start_genome)
        parent_pair_genome, _ = load_genome(parent_path)
        parent_pair_genome.key = -1
    best = {"genome": None, "mean_score": -999.0, "fitness": -999.0, "metric": -999.0, "generation": -1, "result": None}
    if args.parent_paired_validation and parent_pair_genome is not None:
        best = {
            "genome": copy.deepcopy(parent_pair_genome),
            "mean_score": 0.0,
            "fitness": 0.0,
            "metric": 0.0,
            "generation": -1,
            "result": {"mean_score": 0.0, "fitness": 0.0, "paired_parent_baseline": True},
        }
        save_genome(run_dir / "best_genome.pkl", best["genome"], config)
        save_json(
            run_dir / "best_validation.json",
            {
                "paired_parent_baseline": True,
                "selection_metric": 0.0,
                "note": "Parent retained until a candidate beats it on paired validation seeds.",
            },
        )
    archive_descriptors = []
    history_path = run_dir / "history.csv"
    hard_seeds = _load_seed_pool(args.hard_seeds_csv)
    save_json(run_dir / "hard_seed_summary.json", {"count": len(hard_seeds), "seeds": hard_seeds[:200]})
    league_opponents = []
    for opponent_path in args.league_opponents:
        opponent_genome, _ = load_genome(Path(opponent_path))
        league_opponents.append(opponent_genome)
    save_json(
        run_dir / "league_summary.json",
        {
            "opponent_count": len(league_opponents),
            "opponents": [str(p) for p in args.league_opponents],
            "league_episodes": args.league_episodes,
            "league_weight": args.league_weight,
        },
    )

    for generation in range(args.generations):
        tasks = []
        for i, genome in enumerate(population):
            seeds = _mixed_seeds(args, hard_seeds, generation, i, args.episodes, 0, args.hard_seed_ratio)
            tasks.append((genome.key, genome, config, seeds, args.fitness_route, 1.0, [None], None, _reward_params(args)))
        results = _run_tasks(tasks, args.workers)
        descriptors = {int(r["gid"]): r["descriptor"] for r in results}
        novelties = novelty_scores(descriptors, archive_descriptors, k=10) if archive_descriptors else {int(r["gid"]): 0.0 for r in results}
        by_key = {int(r["gid"]): r for r in results}
        league_by_key = {}
        if league_opponents and args.league_episodes > 0 and args.league_weight != 0.0:
            league_tasks = []
            for i, genome in enumerate(population):
                seeds = [
                    args.seed + 50000000 + generation * 100000 + i * 997 + j
                    for j in range(args.league_episodes)
                ]
                league_tasks.append((genome.key, genome, config, seeds, "direct", 1.0, league_opponents, None, _reward_params(args)))
            league_results = _run_tasks(league_tasks, args.workers)
            league_by_key = {int(r["gid"]): r for r in league_results}
        for genome in population:
            r = by_key[int(genome.key)]
            novelty = float(novelties.get(int(genome.key), 0.0))
            league_result = league_by_key.get(int(genome.key))
            league_bonus = args.league_weight * _league_metric(league_result, args) if league_result else 0.0
            genome.fitness = float(r["fitness"] + args.score_weight_selection * r["mean_score"] + args.novelty_weight * novelty + league_bonus)
            genome.elite_result = r
            genome.league_result = league_result
            genome.league_bonus = league_bonus
            genome.elite_novelty = novelty

        ranked = sorted(population, key=lambda g: g.fitness if g.fitness is not None else -1e9, reverse=True)
        score_ranked = sorted(population, key=lambda g: (g.elite_result["mean_score"], g.elite_result["fitness"]), reverse=True)
        validation_candidates = []
        seen = set()
        for genome in ranked[: args.validation_top_k] + score_ranked[: args.score_elite_size]:
            if int(genome.key) not in seen:
                validation_candidates.append(genome)
                seen.add(int(genome.key))

        validation_tasks = []
        validation_task_meta = []
        validation_seed_sets = {}
        bucket_count = max(1, int(args.validation_buckets))
        shared_validation_seed_buckets = None
        if args.shared_validation_seeds:
            shared_validation_seed_buckets = [
                _mixed_seeds(
                    args,
                    hard_seeds,
                    generation,
                    bucket_index,
                    args.validation_episodes,
                    9000000 + bucket_index * 10000000,
                    args.validation_hard_ratio,
                )
                for bucket_index in range(bucket_count)
            ]
        for i, genome in enumerate(validation_candidates):
            for bucket_index in range(bucket_count):
                if shared_validation_seed_buckets:
                    seeds = shared_validation_seed_buckets[bucket_index]
                else:
                    seeds = _mixed_seeds(
                        args,
                        hard_seeds,
                        generation,
                        i + bucket_index * 1009,
                        args.validation_episodes,
                        9000000 + bucket_index * 10000000,
                        args.validation_hard_ratio,
                    )
                validation_seed_sets[(int(genome.key), bucket_index)] = seeds
                validation_task_meta.append((int(genome.key), bucket_index))
                validation_tasks.append((genome.key, genome, config, seeds, args.fitness_route, 1.0, [None], None, _reward_params(args)))
        validation_raw = _run_tasks(validation_tasks, args.workers)
        candidate_bucket_by_key = {int(genome.key): [] for genome in validation_candidates}
        for (gid, _bucket_index), result in zip(validation_task_meta, validation_raw):
            candidate_bucket_by_key[gid].append(result)
        validation = [_aggregate_results(candidate_bucket_by_key[int(genome.key)], int(genome.key)) for genome in validation_candidates]
        val_by_key = {int(r["gid"]): r for r in validation}
        parent_val_by_key = {}
        parent_bucket_by_key = {}
        if args.parent_paired_validation and parent_pair_genome is not None:
            if args.shared_validation_seeds and validation_candidates:
                parent_tasks = [
                    (-1, parent_pair_genome, config, seeds, args.fitness_route, 1.0, [None], None, _reward_params(args))
                    for seeds in shared_validation_seed_buckets
                ]
                parent_bucket_results = _run_tasks(parent_tasks, args.workers)
                parent_agg = _aggregate_results(parent_bucket_results, -1)
                parent_val_by_key = {int(genome.key): parent_agg for genome in validation_candidates}
                parent_bucket_by_key = {int(genome.key): parent_bucket_results for genome in validation_candidates}
            else:
                parent_tasks = []
                parent_task_meta = []
                for genome in validation_candidates:
                    for bucket_index in range(bucket_count):
                        seeds = validation_seed_sets[(int(genome.key), bucket_index)]
                        parent_task_meta.append((int(genome.key), bucket_index))
                        parent_tasks.append((-int(genome.key) - 1, parent_pair_genome, config, seeds, args.fitness_route, 1.0, [None], None, _reward_params(args)))
                parent_validation_raw = _run_tasks(parent_tasks, args.workers)
                parent_bucket_by_key = {int(genome.key): [] for genome in validation_candidates}
                for (gid, _bucket_index), result in zip(parent_task_meta, parent_validation_raw):
                    parent_bucket_by_key[gid].append(result)
                parent_val_by_key = {
                    int(genome.key): _aggregate_results(parent_bucket_by_key[int(genome.key)], -int(genome.key) - 1)
                    for genome in validation_candidates
                }
        for genome in validation_candidates:
            r = val_by_key[int(genome.key)]
            passed_gate = True
            if args.parent_paired_validation:
                parent_r = parent_val_by_key[int(genome.key)]
                metric = _paired_selection_metric(r, parent_r, args)
                passed_gate = _paired_gate(r, parent_r, args) and metric > 0.0
                if args.paired_require_all_buckets:
                    for cand_bucket, parent_bucket in zip(candidate_bucket_by_key[int(genome.key)], parent_bucket_by_key[int(genome.key)]):
                        if not (_paired_gate(cand_bucket, parent_bucket, args) and _paired_selection_metric(cand_bucket, parent_bucket, args) > 0.0):
                            passed_gate = False
                            break
            else:
                parent_r = None
                metric = _selection_metric(r, args)
            if passed_gate and (metric > best["metric"] or (metric == best["metric"] and r["mean_score"] > best["mean_score"])):
                best = {
                    "genome": copy.deepcopy(genome),
                    "mean_score": float(r["mean_score"]),
                    "fitness": float(r["fitness"]),
                    "metric": float(metric),
                    "generation": generation,
                    "result": r,
                }
                save_genome(run_dir / "best_genome.pkl", best["genome"], config)
                if args.parent_paired_validation:
                    payload = _paired_payload(r, parent_r, metric, passed_gate)
                    payload["paired_require_all_buckets"] = bool(args.paired_require_all_buckets)
                    payload["validation_buckets"] = int(bucket_count)
                    payload["paired_bucket_metrics"] = [
                        {
                            "bucket": bucket_index,
                            "metric": _paired_selection_metric(cand_bucket, parent_bucket, args),
                            "passed_gate": _paired_gate(cand_bucket, parent_bucket, args),
                            "candidate": _jsonable_result(cand_bucket),
                            "parent": _jsonable_result(parent_bucket),
                        }
                        for bucket_index, (cand_bucket, parent_bucket) in enumerate(
                            zip(candidate_bucket_by_key[int(genome.key)], parent_bucket_by_key[int(genome.key)])
                        )
                    ]
                else:
                    payload = _jsonable_result(r)
                    payload["selection_metric"] = float(metric)
                save_json(run_dir / "best_validation.json", payload)

        top = ranked[0]
        if args.parent_paired_validation and validation:
            best_val = max(
                validation,
                key=lambda r: (
                    _paired_selection_metric(r, parent_val_by_key[int(r["gid"])], args),
                    r["mean_score"],
                    r["fitness"],
                ),
            )
            best_val_metric = _paired_selection_metric(best_val, parent_val_by_key[int(best_val["gid"])], args)
            best_val_parent = parent_val_by_key[int(best_val["gid"])]
        else:
            best_val = max(validation, key=lambda r: (_selection_metric(r, args), r["mean_score"], r["fitness"])) if validation else None
            best_val_metric = _selection_metric(best_val, args) if best_val else None
            best_val_parent = None
        stats = genome_stats(top)
        row = {
            "generation": generation,
            "best_fitness": float(top.fitness),
            "mean_fitness": float(np.mean([g.fitness for g in population])),
            "quick_best_mean_score": float(top.elite_result["mean_score"]),
            "quick_score_best": float(score_ranked[0].elite_result["mean_score"]),
            "validation_best_mean_score": float(best_val["mean_score"]) if best_val else None,
            "validation_best_metric": float(best_val_metric) if best_val else None,
            "validation_best_lose_rate": float(best_val.get("lose_rate", 0.0)) if best_val else None,
            "validation_best_draw_win_rate": float(best_val.get("draw_win_rate", 0.0)) if best_val else None,
            "validation_best_win_rate": float(best_val.get("win_rate", 0.0)) if best_val else None,
            "validation_parent_mean_score": float(best_val_parent.get("mean_score", 0.0)) if best_val_parent else None,
            "validation_parent_lose_rate": float(best_val_parent.get("lose_rate", 0.0)) if best_val_parent else None,
            "validation_parent_win_rate": float(best_val_parent.get("win_rate", 0.0)) if best_val_parent else None,
            "validation_best_mean_delta": float(best_val.get("mean_score", 0.0) - best_val_parent.get("mean_score", 0.0)) if best_val_parent else None,
            "validation_best_lose_delta": float(best_val.get("lose_rate", 0.0) - best_val_parent.get("lose_rate", 0.0)) if best_val_parent else None,
            "validation_best_win_delta": float(best_val.get("win_rate", 0.0) - best_val_parent.get("win_rate", 0.0)) if best_val_parent else None,
            "best_saved_mean_score": best["mean_score"],
            "best_saved_metric": best["metric"],
            "best_saved_generation": best["generation"],
            "nodes": stats["nodes"],
            "enabled_connections": stats["enabled_connections"],
            "mean_nodes": float(np.mean([genome_stats(g)["nodes"] for g in population])),
            "mean_enabled_connections": float(np.mean([genome_stats(g)["enabled_connections"] for g in population])),
            "activation_counts": str(stats["activation_counts"]),
            "population_activation_counts": str(_population_activation_counts(population)),
            "best_action_entropy": float(top.elite_result["action_entropy"]),
            "best_return_events": float(top.elite_result["return_events"]),
            "best_clear_fraction": float(top.elite_result["clear_fraction"]),
            "best_contact_proxy": float(top.elite_result["contact_proxy"]),
            "best_league_mean_score": float(top.league_result["mean_score"]) if getattr(top, "league_result", None) else None,
            "best_league_win_rate": float(top.league_result["win_rate"]) if getattr(top, "league_result", None) else None,
            "best_league_draw_win_rate": float(top.league_result["draw_win_rate"]) if getattr(top, "league_result", None) else None,
            "best_league_lose_rate": float(top.league_result["lose_rate"]) if getattr(top, "league_result", None) else None,
            "best_league_bonus": float(getattr(top, "league_bonus", 0.0)),
        }
        _append_csv(history_path, row)
        save_json(run_dir / "latest_validation.json", {"row": row, "validation": [_jsonable_result(r) for r in validation]})
        print(json.dumps(row, sort_keys=True), flush=True)

        archive_descriptors.extend([np.asarray(g.elite_result["descriptor"], dtype=np.float32) for g in ranked[: args.elite_size]])
        archive_descriptors = archive_descriptors[-200:]

        elites = []
        seen = set()
        for genome in ranked[: args.elite_size] + score_ranked[: args.score_elite_size]:
            if int(genome.key) not in seen:
                elites.append(copy.deepcopy(genome))
                seen.add(int(genome.key))
        fresh_count = int(round(args.pop_size * args.fresh_fraction))
        next_population = [copy.deepcopy(g) for g in elites]
        while len(next_population) < args.pop_size - fresh_count:
            parent = rng.choice(elites)
            child = _mutated_child(parent, next_key, config, args.mutation_passes + int(np_rng.random() < 0.25))
            next_key += 1
            next_population.append(child)
        if fresh_count > 0:
            fresh = _fresh_population(config, fresh_count, args.seed + 700000 + generation)
            for genome in fresh:
                genome.key = next_key
                next_key += 1
                next_population.append(genome)
        population = next_population[: args.pop_size]

    champion = best["genome"] or copy.deepcopy(sorted(population, key=lambda g: g.fitness or -1e9, reverse=True)[0])
    save_genome(run_dir / "best_genome.pkl", champion, config)
    final_eval = evaluate_genome(champion, config, list(range(args.seed, args.seed + args.final_eval_episodes)), dense=False)
    save_json(run_dir / f"final_eval_{args.final_eval_episodes}.json", final_eval)
    save_json(run_dir / "best_summary.json", {"generation": best["generation"], "mean_score": best["mean_score"], "fitness": best["fitness"], "metric": best["metric"]})
    (run_dir / "diagnosis.md").write_text(
        "# Elite Refinement Diagnosis\n\n"
        f"- Best validation mean score: `{best['mean_score']}` at generation `{best['generation']}`\n"
        f"- Final mean score: `{final_eval['mean_score']}`\n"
        f"- Draw/win rate: `{final_eval['draw_win_rate']}`\n"
        "- No GA weights or demonstrations were used.\n",
        encoding="utf-8",
    )

    fig_root = ROOT / "outputs" / "figures"
    draw_genome(champion, config, fig_root / f"{run_name}_network.png")
    plot_final_activation(champion, fig_root / f"{run_name}_activation_counts.png")
    plot_history(history_path, fig_root / run_name)
    print("RUN_DIR", run_dir)
    print("BEST", json.dumps({"generation": best["generation"], "mean_score": best["mean_score"], "fitness": best["fitness"]}, indent=2))
    print("FINAL_EVAL", json.dumps(final_eval, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
