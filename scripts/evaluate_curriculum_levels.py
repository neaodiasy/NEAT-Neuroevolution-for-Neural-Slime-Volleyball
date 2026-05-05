#!/usr/bin/env python
"""Evaluate a genome against weak-to-full SlimeVolley opponents."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from eval_utils import evaluate_genome
from neat_utils import load_config, load_genome
from v2_training_utils import rollout_v2


def summarize(rows):
    scores = np.asarray([r["score"] for r in rows], dtype=np.float32)
    steps = np.asarray([r["steps"] for r in rows], dtype=np.float32)
    return {
        "episodes": int(len(rows)),
        "mean_score": float(scores.mean()) if len(scores) else 0.0,
        "std_score": float(scores.std()) if len(scores) else 0.0,
        "min_score": float(scores.min()) if len(scores) else 0.0,
        "max_score": float(scores.max()) if len(scores) else 0.0,
        "win_rate": float((scores > 0).mean()) if len(scores) else 0.0,
        "draw_win_rate": float((scores >= 0).mean()) if len(scores) else 0.0,
        "mean_steps": float(steps.mean()) if len(steps) else 0.0,
        "mean_action_entropy": float(np.mean([r["action_entropy"] for r in rows])) if rows else 0.0,
        "mean_contact_proxy": float(np.mean([r["contact_proxy"] for r in rows])) if rows else 0.0,
        "best_min_ball_dist": float(np.min([r["min_ball_dist"] for r in rows])) if rows else 0.0,
        "mean_return_fraction": float(np.mean([r["return_fraction"] for r in rows])) if rows else 0.0,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--genome", required=True)
    p.add_argument("--config", default=None)
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--seed-start", type=int, default=0)
    p.add_argument("--levels", default="0.0,0.25,0.5,0.75,0.95")
    p.add_argument("--output-prefix", default=str(ROOT / "outputs" / "evals" / "curriculum_levels"))
    args = p.parse_args()

    genome, stored_config = load_genome(Path(args.genome))
    config = load_config(Path(args.config)) if args.config else stored_config
    if config is None:
        raise SystemExit("A config is required because the genome pickle did not include one.")

    levels = [float(x.strip()) for x in args.levels.split(",") if x.strip()]
    out_prefix = Path(args.output_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    summary = {}
    detail_rows = []
    for level in levels:
        rows = []
        for i in range(args.episodes):
            seed = args.seed_start + i
            result = rollout_v2(genome, config, seed, route="curriculum", progress=level)
            rows.append(result)
            detail_rows.append({"opponent": f"curriculum_{level:.2f}", "seed": seed, **{k: result[k] for k in ["score", "steps", "action_entropy", "contact_proxy", "min_ball_dist", "return_fraction"]}})
        summary[f"curriculum_{level:.2f}"] = summarize(rows)

    full = evaluate_genome(genome, config, list(range(args.seed_start, args.seed_start + args.episodes)), dense=False)
    summary["full_internal"] = full
    for seed in range(args.seed_start, args.seed_start + args.episodes):
        # Full detail is intentionally limited to score-level summary in eval_genome.
        detail_rows.append({"opponent": "full_internal", "seed": seed, "score": None, "steps": None, "action_entropy": None, "contact_proxy": None, "min_ball_dist": None, "return_fraction": None})

    out_prefix.with_suffix(".json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    with out_prefix.with_suffix(".csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["opponent", "seed", "score", "steps", "action_entropy", "contact_proxy", "min_ball_dist", "return_fraction"])
        writer.writeheader()
        writer.writerows(detail_rows)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
