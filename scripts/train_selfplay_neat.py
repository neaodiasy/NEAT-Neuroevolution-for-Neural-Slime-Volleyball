#!/usr/bin/env python
import argparse
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import neat

from env_utils import inspect_env, save_json, set_global_seed
from eval_utils import assign_selfplay_fitness, evaluate_genome
from neat_utils import EvolutionLogger, load_config, make_network, resolve_config, save_genome


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--generations", type=int, default=5)
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--run-name", default=None)
    p.add_argument("--config", default=str(ROOT / "configs" / "neat_selfplay.cfg"))
    args = p.parse_args()
    set_global_seed(args.seed)
    spec = inspect_env(args.seed)
    run_name = args.run_name or f"selfplay_{time.strftime('%Y%m%d_%H%M%S')}"
    run_dir = ROOT / "outputs" / "runs" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    save_json(run_dir / "env_spec.json", spec.__dict__)
    resolved = resolve_config(Path(args.config), run_dir / "resolved_neat.cfg", spec.observation_dim, spec.action_dim)
    shutil.copy2(Path(args.config), run_dir / "config_template.cfg")
    save_json(run_dir / "command.json", {"route": "selfplay", **vars(args)})

    config = load_config(resolved)
    pop = neat.Population(config)
    pool = []
    pop.add_reporter(neat.StdOutReporter(True))
    pop.add_reporter(neat.Checkpointer(5, filename_prefix=str(run_dir / "checkpoint-")))
    pop.add_reporter(EvolutionLogger(run_dir, lambda best: {"robust_mean_score": evaluate_genome(best, config, [args.seed + 3000], dense=False)["mean_score"]}))

    def eval_genomes(genomes, cfg):
        assign_selfplay_fitness(genomes, cfg, args.seed, args.episodes, pool)
        best = max((g for _, g in genomes), key=lambda g: g.fitness)
        pool.append(make_network(best, cfg))
        del pool[:-5]

    winner = pop.run(eval_genomes, args.generations)
    save_genome(run_dir / "best_genome.pkl", winner, config)
    save_json(run_dir / "final_eval_20.json", evaluate_genome(winner, config, list(range(args.seed, args.seed + 20)), dense=False))
    print("RUN_DIR", run_dir)


if __name__ == "__main__":
    main()
