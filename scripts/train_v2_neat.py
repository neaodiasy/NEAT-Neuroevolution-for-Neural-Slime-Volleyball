#!/usr/bin/env python
"""Train stronger v2 NEAT routes for SlimeVolley."""

from __future__ import annotations

import argparse
import copy
import json
import random
import shutil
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
from neat_utils import load_config, resolve_config, save_genome
from v2_training_utils import (
    DESCRIPTOR_DIM,
    V2Reporter,
    evaluate_genome_v2_task,
    novelty_scores,
    robust_internal_task,
    write_v2_diagnosis,
)
from visualization_utils import draw_genome, plot_final_activation, plot_history


CONFIG_BY_ROUTE = {
    "direct_internal_v2": ROOT / "configs" / "neat_multiact_v2.cfg",
    "curriculum_v2": ROOT / "configs" / "neat_curriculum_v2.cfg",
    "novelty_selfplay_v2": ROOT / "configs" / "neat_novelty_v2.cfg",
    "scripted_drill_v3": ROOT / "configs" / "neat_curriculum_v2.cfg",
    "scripted_mix_v4": ROOT / "configs" / "neat_curriculum_v2.cfg",
    "survival_internal_v3": ROOT / "configs" / "neat_survival_v3.cfg",
    "coop_survival_v3": ROOT / "configs" / "neat_survival_v3.cfg",
}


def _run_tasks(func, tasks, workers: int):
    if workers <= 1:
        return [func(task) for task in tasks]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(func, tasks))


def _route_for_rollout(route: str) -> str:
    if route == "curriculum_v2":
        return "curriculum"
    if route == "novelty_selfplay_v2":
        return "novelty_selfplay"
    if route in ("scripted_drill_v3", "scripted_mix_v4"):
        return "drill"
    if route == "survival_internal_v3":
        return "internal_survival"
    if route == "coop_survival_v3":
        return "coop_survival"
    return "direct"


def _reward_params(args):
    return {
        "score_weight": args.score_weight,
        "contact_weight": args.contact_weight,
        "min_dist_weight": args.min_dist_weight,
        "return_weight": args.return_weight,
        "return_event_weight": args.return_event_weight,
        "clear_weight": args.clear_weight,
        "clear_depth_weight": args.clear_depth_weight,
        "approach_weight": args.approach_weight,
        "danger_penalty": args.danger_penalty,
        "entropy_weight": args.entropy_weight,
        "away_speed_weight": args.away_speed_weight,
        "early_death_penalty": args.early_death_penalty,
        "survival_step_weight": args.survival_step_weight,
    }


def _is_survival_route(route: str) -> bool:
    return route in ("survival_internal_v3", "coop_survival_v3")


def _build_quick_tasks(genomes, config, args, generation, archive_genomes):
    raw_progress = min(1.0, max(0.0, generation / max(1, args.generations - 1)))
    progress = args.curriculum_min_progress + (args.curriculum_max_progress - args.curriculum_min_progress) * (raw_progress ** args.curriculum_power)
    base_route = _route_for_rollout(args.route)
    if args.interleaved_curriculum:
        base_route = "interleaved_curriculum"
    items = list(genomes)
    tasks = []
    for idx, (gid, genome) in enumerate(items):
        seeds = [args.seed + generation * 100000 + gid * 997 + i for i in range(args.episodes)]
        opponents = [None]
        max_steps = None
        route = base_route
        if args.route in ("curriculum_v2", "scripted_drill_v3", "scripted_mix_v4"):
            # Early curriculum gives more quick feedback; later it becomes full-length.
            max_steps = args.drill_steps if args.route in ("scripted_drill_v3", "scripted_mix_v4") else int(1000 + 2000 * progress)
            if args.interleaved_curriculum:
                levels = [float(x) for x in args.curriculum_levels.split(",")]
                start_weights = np.asarray([float(x) for x in args.curriculum_weights_start.split(",")], dtype=np.float32)
                end_weights = np.asarray([float(x) for x in args.curriculum_weights_end.split(",")], dtype=np.float32)
                if len(levels) != len(start_weights) or len(levels) != len(end_weights):
                    raise ValueError("--curriculum-levels, --curriculum-weights-start, and --curriculum-weights-end must have the same length.")
                weights = start_weights + (end_weights - start_weights) * raw_progress
                progress_payload = {"levels": levels, "weights": weights.tolist()}
                if args.route == "scripted_drill_v3":
                    route = "interleaved_drill"
                elif args.route == "scripted_mix_v4":
                    route = "interleaved_drill_internal"
                    progress_payload["internal_weight"] = args.internal_quick_weight
            else:
                if args.route == "scripted_mix_v4":
                    route = "interleaved_drill_internal"
                    progress_payload = {
                        "levels": [progress],
                        "weights": [1.0],
                        "internal_weight": args.internal_quick_weight,
                    }
                else:
                    progress_payload = progress
        elif args.route == "novelty_selfplay_v2":
            peer = items[(idx + generation + 1) % len(items)][1] if len(items) > 1 else None
            opponents = []
            if archive_genomes:
                opponents.extend(archive_genomes[-min(4, len(archive_genomes)):])
            if peer is not None:
                opponents.append(peer)
            if not opponents:
                opponents = [None]
            progress_payload = progress
        elif _is_survival_route(args.route) and args.quick_max_steps > 0:
            max_steps = int(args.quick_max_steps)
            progress_payload = progress
        else:
            progress_payload = progress
        tasks.append((gid, genome, config, seeds, route, progress_payload, opponents, max_steps, _reward_params(args)))
    return tasks


def _write_notes(run_dir: Path, args, sources):
    text = f"""# V2 Notes

Route: `{args.route}`

This run implements the v2 attack plan after diagnosing `direct_g30`.

- NEAT: keeps feed-forward networks, increases structural mutation, reduces deletion, and uses speciation to protect new structures.
- SlimeVolley/Neural Slime Volleyball: uses population-based neuroevolution and self-play/archive ideas while probing the built-in baseline to avoid pure self-play transfer failure.
- Novelty search: uses behavior descriptor distance over position, contact proxy, return behavior, action entropy, survival, and score distribution.
- Curriculum: weak-to-strong baseline opponent is implemented with delayed/noisy/action-dropout internal baseline actions, while robust selection is always measured against the full internal AI.

References consulted:

- NEAT original paper page: {sources['neat']}
- SlimeVolleyGym TRAINING.md: {sources['training']}
- Neural Slime Volleyball blog: {sources['blog']}
- Novelty search paper page: {sources['novelty']}
"""
    (run_dir / "notes.md").write_text(text, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--route", choices=sorted(CONFIG_BY_ROUTE), required=True)
    parser.add_argument("--generations", type=int, default=100)
    parser.add_argument("--pop-size", type=int, default=200)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument("--top-k", type=int, default=12)
    parser.add_argument("--robust-episodes", type=int, default=12)
    parser.add_argument("--archive-size", type=int, default=20)
    parser.add_argument("--internal-probes", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--config", default=None)
    parser.add_argument("--final-eval-episodes", type=int, default=100)
    parser.add_argument("--checkpoint-interval", type=int, default=10)
    parser.add_argument("--curriculum-min-progress", type=float, default=0.0)
    parser.add_argument("--curriculum-max-progress", type=float, default=1.0)
    parser.add_argument("--curriculum-power", type=float, default=1.0)
    parser.add_argument("--robust-mix-start", type=float, default=0.65)
    parser.add_argument("--robust-mix-end", type=float, default=0.65)
    parser.add_argument("--internal-score-weight", type=float, default=8.0)
    parser.add_argument("--interleaved-curriculum", action="store_true")
    parser.add_argument("--curriculum-levels", default="0.0,0.35,0.65,0.9")
    parser.add_argument("--curriculum-weights-start", default="0.35,0.30,0.20,0.15")
    parser.add_argument("--curriculum-weights-end", default="0.10,0.20,0.30,0.40")
    parser.add_argument("--score-weight", type=float, default=18.0)
    parser.add_argument("--contact-weight", type=float, default=38.0)
    parser.add_argument("--min-dist-weight", type=float, default=20.0)
    parser.add_argument("--return-weight", type=float, default=24.0)
    parser.add_argument("--return-event-weight", type=float, default=0.0)
    parser.add_argument("--clear-weight", type=float, default=0.0)
    parser.add_argument("--clear-depth-weight", type=float, default=0.0)
    parser.add_argument("--approach-weight", type=float, default=0.0)
    parser.add_argument("--danger-penalty", type=float, default=0.0)
    parser.add_argument("--entropy-weight", type=float, default=3.5)
    parser.add_argument("--away-speed-weight", type=float, default=5.0)
    parser.add_argument("--early-death-penalty", type=float, default=0.025)
    parser.add_argument("--drill-steps", type=int, default=420)
    parser.add_argument("--internal-quick-weight", type=float, default=0.35)
    parser.add_argument("--survival-step-weight", type=float, default=0.12)
    parser.add_argument("--action-mode", choices=["binary", "table"], default="binary")
    parser.add_argument("--obs-mode", choices=["raw", "augmented"], default="raw")
    parser.add_argument("--quick-max-steps", type=int, default=0)
    args = parser.parse_args()

    set_global_seed(args.seed)
    random.seed(args.seed)
    spec = inspect_env(args.seed)
    run_name = args.run_name or f"{args.route}_{time.strftime('%Y%m%d_%H%M%S')}"
    run_dir = ROOT / "outputs" / "runs" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    config_template = Path(args.config) if args.config else CONFIG_BY_ROUTE[args.route]
    output_dim = len(spec.action_table or []) if args.action_mode == "table" and spec.action_table else spec.action_dim
    input_dim = len(encode_observation(np.zeros(spec.observation_dim, dtype=np.float32), args.obs_mode))
    resolved = resolve_config(
        config_template,
        run_dir / "resolved_neat.cfg",
        input_dim,
        output_dim,
        replacements={"POP_SIZE": args.pop_size},
    )
    shutil.copy2(config_template, run_dir / "config_template.cfg")
    save_json(run_dir / "env_spec.json", spec.__dict__)
    save_json(run_dir / "command.json", vars(args))
    _write_notes(
        run_dir,
        args,
        {
            "neat": "https://nn.cs.utexas.edu/?stanley:ec02",
            "training": "https://github.com/hardmaru/slimevolleygym/blob/master/TRAINING.md",
            "blog": "https://blog.otoro.net/2015/03/28/neural-slime-volleyball/",
            "novelty": "https://eplex.cs.ucf.edu/publications/2011/lehman_gecco11b.pdf",
        },
    )

    config = load_config(resolved)
    config.action_mode = args.action_mode
    config.obs_mode = args.obs_mode
    population = neat.Population(config)
    population.add_reporter(neat.StdOutReporter(True))
    population.add_reporter(neat.Checkpointer(args.checkpoint_interval, filename_prefix=str(run_dir / "checkpoint-")))
    population.add_reporter(V2Reporter(run_dir))

    archive_genomes = []
    archive_descriptors = []
    best_champion = {"genome": None, "robust_mean_score": -999.0, "robust_fitness": -999.0, "generation": -1}

    def eval_genomes(genomes, cfg):
        generation = population.generation
        quick_tasks = _build_quick_tasks(genomes, cfg, args, generation, archive_genomes)
        quick_results = _run_tasks(evaluate_genome_v2_task, quick_tasks, args.workers)
        by_gid = {r["gid"]: r for r in quick_results}
        descriptors = {r["gid"]: r["descriptor"] for r in quick_results}
        novelties = novelty_scores(descriptors, archive_descriptors, k=10) if args.route == "novelty_selfplay_v2" else {}

        for gid, genome in genomes:
            result = by_gid[gid]
            novelty = novelties.get(gid, 0.0)
            fitness = result["fitness"]
            if args.route == "novelty_selfplay_v2":
                fitness += 14.0 * novelty
                fitness += 5.0 * result["action_entropy"]
                fitness += 0.8 * result["mean_score"]
            genome.fitness = float(fitness)
            genome.v2_action_entropy = result["action_entropy"]
            genome.v2_contact_proxy = result["contact_proxy"]
            genome.v2_min_ball_dist = result["min_ball_dist"]
            genome.v2_return_fraction = result["return_fraction"]
            genome.v2_return_events = result["return_events"]
            genome.v2_clear_fraction = result["clear_fraction"]
            genome.v2_left_clear_depth = result["left_clear_depth"]
            genome.v2_novelty = novelty
            genome.v2_descriptor = result["descriptor"]

        ranked = sorted(genomes, key=lambda item: item[1].fitness, reverse=True)[: args.top_k]
        robust_tasks = []
        for gid, genome in ranked:
            seeds = [args.seed + 900000 + generation * 10000 + gid * 37 + i for i in range(args.robust_episodes)]
            if _is_survival_route(args.route):
                robust_tasks.append((gid, genome, cfg, seeds, "internal_survival", 1.0, [None], None, _reward_params(args)))
            else:
                robust_tasks.append((gid, genome, cfg, seeds, _reward_params(args)))
        robust_results = _run_tasks(evaluate_genome_v2_task if _is_survival_route(args.route) else robust_internal_task, robust_tasks, args.workers)
        robust_by_gid = {r["gid"]: r for r in robust_results}

        for gid, genome in ranked:
            robust = robust_by_gid[gid]
            raw_progress = min(1.0, max(0.0, generation / max(1, args.generations - 1)))
            robust_mix = args.robust_mix_start + (args.robust_mix_end - args.robust_mix_start) * raw_progress
            genome.v2_robust_mean_score = robust["mean_score"]
            genome.v2_robust_fitness = robust["fitness"]
            genome.fitness = (1.0 - robust_mix) * genome.fitness + robust_mix * robust["fitness"] + args.internal_score_weight * robust["mean_score"]
            selection_metric = robust["fitness"] + args.internal_score_weight * robust["mean_score"] if _is_survival_route(args.route) else robust["mean_score"]
            if (
                robust["mean_score"] > best_champion["robust_mean_score"]
                or (
                    robust["mean_score"] == best_champion["robust_mean_score"]
                    and robust["fitness"] > best_champion["robust_fitness"]
                )
            ):
                best_champion.update(
                    {
                        "genome": copy.deepcopy(genome),
                        "robust_mean_score": float(robust["mean_score"]),
                        "robust_fitness": float(robust["fitness"]),
                        "selection_metric": float(selection_metric),
                        "generation": generation,
                    }
                )

        if ranked:
            archive_candidate = copy.deepcopy(ranked[0][1])
            archive_genomes.append(archive_candidate)
            archive_descriptors.append(np.asarray(getattr(archive_candidate, "v2_descriptor", np.zeros(DESCRIPTOR_DIM)), dtype=np.float32))
            del archive_genomes[:-args.archive_size]
            del archive_descriptors[:-args.archive_size]

        save_json(
            run_dir / "latest_generation_probe.json",
            {
                "generation": generation,
                "best_champion_generation": best_champion["generation"],
                "best_champion_robust_mean_score": best_champion["robust_mean_score"],
                "best_champion_robust_fitness": best_champion["robust_fitness"],
                "best_champion_selection_metric": best_champion.get("selection_metric"),
                "top_robust": [
                    {
                        "gid": int(r["gid"]),
                        "mean_score": r["mean_score"],
                        "fitness": r["fitness"],
                        "action_entropy": r["action_entropy"],
                        "contact_proxy": r["contact_proxy"],
                        "min_ball_dist": r["min_ball_dist"],
                        "return_events": r["return_events"],
                        "clear_fraction": r["clear_fraction"],
                        "left_clear_depth": r["left_clear_depth"],
                    }
                    for r in robust_results
                ],
            },
        )

    winner = population.run(eval_genomes, args.generations)
    champion = best_champion["genome"] if best_champion["genome"] is not None else winner
    save_genome(run_dir / "best_genome.pkl", champion, config)
    save_json(
        run_dir / "best_champion_probe.json",
        {
            "generation": best_champion["generation"],
            "robust_mean_score": best_champion["robust_mean_score"],
            "robust_fitness": best_champion["robust_fitness"],
            "selection_metric": best_champion.get("selection_metric"),
        },
    )

    eval_seeds = list(range(args.seed, args.seed + args.final_eval_episodes))
    final_eval = evaluate_genome(champion, config, eval_seeds, dense=False)
    save_json(run_dir / f"final_eval_{args.final_eval_episodes}.json", final_eval)
    write_v2_diagnosis(run_dir, final_eval, args.route)

    fig_root = ROOT / "outputs" / "figures"
    draw_genome(champion, config, fig_root / f"{run_name}_network.png")
    plot_final_activation(champion, fig_root / f"{run_name}_activation_counts.png")
    plot_history(run_dir / "history.csv", fig_root / run_name)

    print("RUN_DIR", run_dir)
    print(
        "BEST_CHAMPION",
        json.dumps(
            {
                "generation": best_champion["generation"],
                "robust_mean_score": best_champion["robust_mean_score"],
                "robust_fitness": best_champion["robust_fitness"],
                "selection_metric": best_champion.get("selection_metric"),
            },
            indent=2,
        ),
    )
    print("FINAL_EVAL", json.dumps(final_eval, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
