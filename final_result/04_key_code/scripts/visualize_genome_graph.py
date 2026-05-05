#!/usr/bin/env python
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from neat_utils import load_config, load_genome
from visualization_utils import draw_genome, plot_final_activation


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--genome", required=True)
    p.add_argument("--config", default=None)
    p.add_argument("--output", default=str(ROOT / "outputs" / "figures" / "final_network.png"))
    args = p.parse_args()
    genome, stored_config = load_genome(Path(args.genome))
    config = load_config(Path(args.config)) if args.config else stored_config
    draw_genome(genome, config, Path(args.output))
    plot_final_activation(genome, Path(args.output).with_name("final_activation_counts.png"))
    print(args.output)


if __name__ == "__main__":
    main()
