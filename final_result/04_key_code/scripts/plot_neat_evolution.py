#!/usr/bin/env python
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from visualization_utils import plot_history


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--history", required=True)
    p.add_argument("--output-dir", default=str(ROOT / "outputs" / "figures"))
    args = p.parse_args()
    plot_history(Path(args.history), Path(args.output_dir))
    print(args.output_dir)


if __name__ == "__main__":
    main()
