#!/usr/bin/env python
"""Run several cheap refinement screens before spending on scale-up.

This is an experiment manager for the current NEAT champion. It launches a
small set of `run_drawsafe_refinement_pipeline.py` sessions with different
selection pressures, compares each candidate to the parent on matched seed
ranges, and writes a leaderboard. A larger scale-up is only recommended when a
screen actually beats the parent.

No GA weights, GA policy conversion, or demonstration data are used.
"""

from __future__ import annotations

import argparse
import csv
import json
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable


VARIANTS = [
    {
        "name": "attack_floor",
        "generations": 30,
        "pop_size": 160,
        "elite_size": 32,
        "score_elite_size": 16,
        "episodes": 6,
        "validation_top_k": 28,
        "validation_episodes": 64,
        "hard_seed_ratio": 0.15,
        "validation_hard_ratio": 0.10,
        "max_lose_rate": 0.12,
        "min_draw_win_rate": 0.86,
        "min_win_rate": 0.11,
        "lose_rate_penalty": 1.0,
        "lose_rate_violation_penalty": 4.0,
        "draw_win_bonus": 0.05,
        "draw_win_violation_penalty": 2.5,
        "win_rate_bonus": 2.2,
        "win_rate_violation_penalty": 10.0,
        "score_weight_selection": 180.0,
        "novelty_weight": 3.0,
    },
    {
        "name": "balanced_lowhard",
        "generations": 35,
        "pop_size": 160,
        "elite_size": 32,
        "score_elite_size": 16,
        "episodes": 6,
        "validation_top_k": 28,
        "validation_episodes": 64,
        "hard_seed_ratio": 0.10,
        "validation_hard_ratio": 0.10,
        "max_lose_rate": 0.11,
        "min_draw_win_rate": 0.87,
        "min_win_rate": 0.10,
        "lose_rate_penalty": 1.2,
        "lose_rate_violation_penalty": 4.5,
        "draw_win_bonus": 0.08,
        "draw_win_violation_penalty": 2.8,
        "win_rate_bonus": 1.7,
        "win_rate_violation_penalty": 9.0,
        "score_weight_selection": 155.0,
        "novelty_weight": 2.5,
    },
    {
        "name": "frontier_guard",
        "generations": 35,
        "pop_size": 160,
        "elite_size": 32,
        "score_elite_size": 16,
        "episodes": 6,
        "validation_top_k": 28,
        "validation_episodes": 64,
        "hard_seed_ratio": 0.18,
        "validation_hard_ratio": 0.15,
        "max_lose_rate": 0.10,
        "min_draw_win_rate": 0.88,
        "min_win_rate": 0.09,
        "lose_rate_penalty": 1.5,
        "lose_rate_violation_penalty": 5.0,
        "draw_win_bonus": 0.10,
        "draw_win_violation_penalty": 3.0,
        "win_rate_bonus": 1.6,
        "win_rate_violation_penalty": 8.0,
        "score_weight_selection": 145.0,
        "novelty_weight": 2.5,
    },
]


def read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def format_cmd(cmd: list[str]) -> str:
    return " ".join(shlex.quote(str(x)) for x in cmd)


def weighted_mean(items: list[dict], key: str) -> Optional[float]:
    total = 0
    acc = 0.0
    for item in items:
        n = int(item.get("episodes") or 0)
        if n <= 0 or item.get(key) is None:
            continue
        total += n
        acc += n * float(item[key])
    if total <= 0:
        return None
    return acc / total


def summarize_session(summary: dict) -> dict:
    parent_a = summary.get("parent_post_range", {})
    parent_b = summary.get("parent_post_fresh_range", {})
    post_a = summary.get("post_seed_audit", {})
    post_b = summary.get("post_fresh_seed_audit", {})
    parent_ranges = [parent_a, parent_b]
    post_ranges = [post_a, post_b]
    row = {
        "session": summary.get("session"),
        "run_name": summary.get("run_name"),
        "parent_mean": weighted_mean(parent_ranges, "mean_score"),
        "candidate_mean": weighted_mean(post_ranges, "mean_score"),
        "parent_win": weighted_mean(parent_ranges, "win_rate"),
        "candidate_win": weighted_mean(post_ranges, "win_rate"),
        "parent_lose": weighted_mean(parent_ranges, "lose_rate"),
        "candidate_lose": weighted_mean(post_ranges, "lose_rate"),
        "parent_draw_win": weighted_mean(parent_ranges, "draw_win_rate"),
        "candidate_draw_win": weighted_mean(post_ranges, "draw_win_rate"),
        "range_a_parent_mean": parent_a.get("mean_score"),
        "range_a_candidate_mean": post_a.get("mean_score"),
        "range_b_parent_mean": parent_b.get("mean_score"),
        "range_b_candidate_mean": post_b.get("mean_score"),
        "final_eval_mean": summary.get("final_eval", {}).get("mean_score"),
        "best_genome": summary.get("paths", {}).get("best_genome"),
    }
    if row["parent_mean"] is not None and row["candidate_mean"] is not None:
        row["mean_delta"] = row["candidate_mean"] - row["parent_mean"]
    else:
        row["mean_delta"] = None
    if row["parent_win"] is not None and row["candidate_win"] is not None:
        row["win_delta"] = row["candidate_win"] - row["parent_win"]
    else:
        row["win_delta"] = None
    if row["parent_lose"] is not None and row["candidate_lose"] is not None:
        row["lose_delta"] = row["candidate_lose"] - row["parent_lose"]
    else:
        row["lose_delta"] = None
    return row


def variant_args(variant: dict, args, seed: int) -> list[str]:
    session_name = f"{args.session_prefix}_{variant['name']}"
    cmd = [
        PYTHON,
        "scripts/run_drawsafe_refinement_pipeline.py",
        "--session-name",
        session_name,
        "--budget-mode",
        "small",
        "--generations",
        str(variant["generations"]),
        "--pop-size",
        str(variant["pop_size"]),
        "--elite-size",
        str(variant["elite_size"]),
        "--score-elite-size",
        str(variant["score_elite_size"]),
        "--episodes",
        str(variant["episodes"]),
        "--validation-top-k",
        str(variant["validation_top_k"]),
        "--validation-episodes",
        str(variant["validation_episodes"]),
        "--final-eval-episodes",
        "100",
        "--post-audit-end",
        str(args.post_audit_end),
        "--post-fresh-audit-end",
        str(args.post_fresh_audit_end),
        "--fresh-audit-end",
        "1999",
        "--parent-fresh-audit-csv",
        args.parent_fresh_audit_csv,
        "--parent-fresh-audit-json",
        args.parent_fresh_audit_json,
        "--workers",
        str(args.workers),
        "--seed",
        str(seed),
        "--validation-selection-mode",
        "balanced",
        "--hard-seed-ratio",
        str(variant["hard_seed_ratio"]),
        "--validation-hard-ratio",
        str(variant["validation_hard_ratio"]),
        "--max-lose-rate",
        str(variant["max_lose_rate"]),
        "--min-draw-win-rate",
        str(variant["min_draw_win_rate"]),
        "--min-win-rate",
        str(variant["min_win_rate"]),
        "--lose-rate-penalty",
        str(variant["lose_rate_penalty"]),
        "--lose-rate-violation-penalty",
        str(variant["lose_rate_violation_penalty"]),
        "--draw-win-bonus",
        str(variant["draw_win_bonus"]),
        "--draw-win-violation-penalty",
        str(variant["draw_win_violation_penalty"]),
        "--win-rate-bonus",
        str(variant["win_rate_bonus"]),
        "--win-rate-violation-penalty",
        str(variant["win_rate_violation_penalty"]),
        "--score-weight-selection",
        str(variant["score_weight_selection"]),
        "--novelty-weight",
        str(variant["novelty_weight"]),
        "--max-hours",
        str(args.per_screen_hours),
        "--heartbeat",
        str(args.heartbeat),
    ]
    return cmd


def scale_command(best_variant: dict, args, seed: int, session_suffix: str = "scale") -> list[str]:
    session_name = f"{args.session_prefix}_{best_variant['name']}_{session_suffix}"
    cmd = variant_args(best_variant, args, seed)
    replacements = {
        "--session-name": session_name,
        "--budget-mode": "medium",
        "--generations": str(args.scale_generations),
        "--pop-size": str(args.scale_pop_size),
        "--elite-size": str(args.scale_elite_size),
        "--score-elite-size": str(args.scale_score_elite_size),
        "--episodes": str(args.scale_episodes),
        "--validation-top-k": str(args.scale_validation_top_k),
        "--validation-episodes": str(args.scale_validation_episodes),
        "--post-audit-end": "999",
        "--post-fresh-audit-end": "1999",
        "--seed": str(seed),
        "--max-hours": str(args.scale_hours),
    }
    out = []
    i = 0
    while i < len(cmd):
        token = cmd[i]
        out.append(token)
        if token in replacements:
            i += 1
            if i < len(cmd):
                out.append(replacements[token])
            else:
                raise ValueError(f"Option {token} has no value in generated command")
        i += 1
    return out


def run_cmd(cmd: list[str], cwd: Path, log_path: Path, dry_run: bool = False) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(format_cmd(cmd))
    if dry_run:
        return 0
    with log_path.open("a", encoding="utf-8") as log:
        log.write("\n\n$ " + format_cmd(cmd) + "\n")
        log.flush()
        return subprocess.run(cmd, cwd=str(cwd), stdout=log, stderr=subprocess.STDOUT).returncode


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--session-prefix", default="stage2_grid_v5")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--base-seed", type=int, default=29100)
    parser.add_argument("--max-screens", type=int, default=len(VARIANTS))
    parser.add_argument("--post-audit-end", type=int, default=399)
    parser.add_argument("--post-fresh-audit-end", type=int, default=1399)
    parser.add_argument("--parent-fresh-audit-csv", default="outputs/evals/stage2_drawsafe_v3_parent_seed1000_1999.csv")
    parser.add_argument("--parent-fresh-audit-json", default="outputs/evals/stage2_drawsafe_v3_parent_seed1000_1999.json")
    parser.add_argument("--per-screen-hours", type=float, default=4.0)
    parser.add_argument("--heartbeat", type=int, default=60)
    parser.add_argument("--min-mean-delta", type=float, default=0.005)
    parser.add_argument("--min-win-rate", type=float, default=0.08)
    parser.add_argument("--max-lose-rate", type=float, default=0.11)
    parser.add_argument("--gate-mode", choices=["strict", "mean"], default="strict")
    parser.add_argument("--scale-if-pass", action="store_true")
    parser.add_argument("--scale-generations", type=int, default=80)
    parser.add_argument("--scale-pop-size", type=int, default=192)
    parser.add_argument("--scale-elite-size", type=int, default=36)
    parser.add_argument("--scale-score-elite-size", type=int, default=20)
    parser.add_argument("--scale-episodes", type=int, default=8)
    parser.add_argument("--scale-validation-top-k", type=int, default=32)
    parser.add_argument("--scale-validation-episodes", type=int, default=96)
    parser.add_argument("--scale-hours", type=float, default=12.0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    grid_dir = ROOT / "outputs" / "refinement_sessions" / f"{args.session_prefix}_grid"
    grid_dir.mkdir(parents=True, exist_ok=True)
    write_json(grid_dir / "variants.json", {"variants": VARIANTS[: args.max_screens], "args": vars(args)})

    leaderboard = []
    for idx, variant in enumerate(VARIANTS[: args.max_screens]):
        seed = args.base_seed + idx * 1000
        cmd = variant_args(variant, args, seed)
        session_name = f"{args.session_prefix}_{variant['name']}"
        summary_path = ROOT / "outputs" / "refinement_sessions" / session_name / "summary.json"
        if not summary_path.exists() or args.dry_run:
            code = run_cmd(cmd, ROOT, grid_dir / f"{variant['name']}.log", args.dry_run)
            if code:
                print(f"[failed] {variant['name']} exit={code}")
                continue
        summary = read_json(summary_path)
        if summary:
            row = summarize_session(summary)
            row["variant"] = variant["name"]
            row["seed"] = seed
            leaderboard.append(row)

    leaderboard.sort(key=lambda r: (r.get("mean_delta") is not None, r.get("mean_delta") or -999, r.get("candidate_mean") or -999), reverse=True)
    if leaderboard:
        fieldnames = list(leaderboard[0].keys())
        with (grid_dir / "leaderboard.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(leaderboard)

    best = leaderboard[0] if leaderboard else {}
    best_variant = next((v for v in VARIANTS if v["name"] == best.get("variant")), None)
    strict_pass_gate = bool(
        best
        and best.get("mean_delta") is not None
        and float(best["mean_delta"]) >= args.min_mean_delta
        and float(best.get("candidate_win") or 0.0) >= args.min_win_rate
        and float(best.get("candidate_lose") or 1.0) <= args.max_lose_rate
    )
    mean_pass_gate = bool(
        best
        and best.get("mean_delta") is not None
        and float(best["mean_delta"]) >= args.min_mean_delta
        and float(best.get("candidate_mean") or -999.0) > float(best.get("parent_mean") or 999.0)
        and float(best.get("candidate_win") or 0.0) > float(best.get("parent_win") or 1.0)
    )
    pass_gate = strict_pass_gate if args.gate_mode == "strict" else mean_pass_gate

    report = [
        f"# Refinement Screen Grid: {args.session_prefix}",
        "",
        "No GA weights, GA conversion, or demonstration data were used.",
        "",
        f"- Screens run: `{len(leaderboard)}`",
        f"- Best variant: `{best.get('variant')}`",
        f"- Best mean delta: `{best.get('mean_delta')}`",
        f"- Best candidate mean/win/lose: `{best.get('candidate_mean')}` / `{best.get('candidate_win')}` / `{best.get('candidate_lose')}`",
        f"- Parent mean/win/lose on matched ranges: `{best.get('parent_mean')}` / `{best.get('parent_win')}` / `{best.get('parent_lose')}`",
        f"- Strict scale gate passed: `{strict_pass_gate}`",
        f"- Mean-score scale gate passed: `{mean_pass_gate}`",
        f"- Active gate mode: `{args.gate_mode}`",
        f"- Active scale gate passed: `{pass_gate}`",
        "",
    ]
    if best_variant is not None:
        scmd = scale_command(best_variant, args, args.base_seed + 90000)
        write_json(
            grid_dir / "scale_command.json",
            {"command": scmd, "pass_gate": pass_gate, "strict_pass_gate": strict_pass_gate, "mean_pass_gate": mean_pass_gate, "best": best},
        )
        report.extend(["## Scale Command", "", "```bash", "cd /Users/zhongxin/sakana-task1-clean-neat", "", " ".join(shlex.quote(x) for x in scmd), "```", ""])
        if pass_gate and args.scale_if_pass and not args.dry_run:
            code = run_cmd(scmd, ROOT, grid_dir / "scale.log", False)
            report.append(f"Scale command exit code: `{code}`")
        elif pass_gate:
            report.append("The scale gate passed. Run the command above to spend the larger budget.")
        else:
            report.append("The active scale gate did not pass. Do not spend the larger budget under this gate mode.")
    (grid_dir / "summary.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    write_json(
        grid_dir / "summary.json",
        {"leaderboard": leaderboard, "pass_gate": pass_gate, "strict_pass_gate": strict_pass_gate, "mean_pass_gate": mean_pass_gate, "best": best},
    )
    print("\n".join(report))


if __name__ == "__main__":
    main()
