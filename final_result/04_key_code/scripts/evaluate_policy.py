#!/usr/bin/env python
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from eval_utils import evaluate_genome
from neat_utils import load_config, load_genome


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--genome", required=True)
    p.add_argument("--config", default=None)
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--seed-start", type=int, default=0)
    p.add_argument("--output", default=None)
    args = p.parse_args()
    genome, stored_config = load_genome(Path(args.genome))
    config = load_config(Path(args.config)) if args.config else stored_config
    if config is None:
        raise SystemExit("A config is required because the genome pickle did not include one.")
    seeds = list(range(args.seed_start, args.seed_start + args.episodes))
    result = evaluate_genome(genome, config, seeds, dense=False)
    text = json.dumps(result, indent=2, sort_keys=True)
    print(text)
    out = Path(args.output) if args.output else ROOT / "outputs" / "evals" / "eval_100.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
