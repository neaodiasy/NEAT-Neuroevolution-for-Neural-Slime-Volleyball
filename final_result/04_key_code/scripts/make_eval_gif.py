#!/usr/bin/env python
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import imageio.v2 as imageio
from slimevolleygym.slimevolley import setPixelObsMode

from eval_utils import rollout_genome
from neat_utils import load_config, load_genome


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--genome", required=True)
    p.add_argument("--config", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", default=str(ROOT / "outputs" / "gifs" / "neat_vs_internal.gif"))
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--stride", type=int, default=2)
    args = p.parse_args()
    genome, stored_config = load_genome(Path(args.genome))
    config = load_config(Path(args.config)) if args.config else stored_config
    setPixelObsMode()
    result = rollout_genome(genome, config, args.seed, dense=False, collect_frames=True)
    frames = result["frames"][:: max(1, args.stride)]
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(out, frames, fps=args.fps)
    print(out, {"score": result["score"], "steps": result["steps"]})


if __name__ == "__main__":
    main()
