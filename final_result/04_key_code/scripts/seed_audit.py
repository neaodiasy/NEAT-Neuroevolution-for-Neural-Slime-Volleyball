#!/usr/bin/env python
import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from eval_utils import rollout_genome
from neat_utils import genome_stats, load_config, load_genome


def _rollout_task(payload):
    seed, genome, config = payload
    result = rollout_genome(genome, config, seed, dense=False)
    return {"seed": seed, "score": result["score"], "steps": result["steps"]}


def summarize_audit(rows, seeds, genome):
    import numpy as np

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
        "lose_rate": float((scores < 0).mean()) if len(scores) else 0.0,
        "mean_steps": float(steps.mean()) if len(steps) else 0.0,
        "losing_seeds": [int(seed) for seed, score in zip(seeds, scores) if score < 0],
        **genome_stats(genome),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--genome", required=True)
    p.add_argument("--config", default=None)
    p.add_argument("--seed-start", type=int, default=0)
    p.add_argument("--seed-end", type=int, default=999)
    p.add_argument("--output-prefix", default=str(ROOT / "outputs" / "evals" / "seed_audit"))
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    genome, stored_config = load_genome(Path(args.genome))
    config = load_config(Path(args.config)) if args.config else stored_config
    seeds = list(range(args.seed_start, args.seed_end + 1))
    if args.workers <= 1:
        rows = [_rollout_task((seed, genome, config)) for seed in seeds]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            rows = list(ex.map(_rollout_task, [(seed, genome, config) for seed in seeds]))
    prefix = Path(args.output_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    with (prefix.with_suffix(".csv")).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["seed", "score", "steps"])
        writer.writeheader()
        writer.writerows(rows)
    summary = summarize_audit(rows, seeds, genome)
    prefix.with_suffix(".json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
