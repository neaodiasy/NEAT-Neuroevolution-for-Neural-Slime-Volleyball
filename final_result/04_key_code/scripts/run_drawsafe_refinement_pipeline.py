#!/usr/bin/env python
"""One-command draw-safe refinement pipeline for the current NEAT champion.

The pipeline is intentionally conservative:

1. audit the parent champion on fresh seeds;
2. merge old and fresh losing seeds into a hard-seed file;
3. fine-tune from the parent with draw-safe validation;
4. run 0-999 and fresh-range seed audits for the refined champion;
5. create a GIF and write a reproducible summary.

No GA weights, GA policy conversion, or demonstration data are used.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional, Union

ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable


def rel_or_abs(path: Union[str, Path]) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def tail_text(path: Path, max_lines: int = 3) -> str:
    if not path.exists():
        return ""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lines[-max_lines:])


def format_cmd(cmd: list[str]) -> str:
    return " ".join(shlex.quote(str(x)) for x in cmd)


def run_cmd(
    cmd: list[str],
    cwd: Path,
    log_path: Path,
    *,
    heartbeat: int,
    deadline: Optional[float],
    skip_if: Optional[Path] = None,
    force: bool = False,
) -> int:
    if skip_if is not None and skip_if.exists() and not force:
        print(f"[skip] {skip_if.relative_to(ROOT) if skip_if.is_relative_to(ROOT) else skip_if}")
        return 0

    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log:
        log.write("\n\n$ " + format_cmd(cmd) + "\n")
        log.flush()
        print(f"[run] {format_cmd(cmd)}")
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
            preexec_fn=os.setsid if hasattr(os, "setsid") else None,
        )
        start = time.time()
        while True:
            code = proc.poll()
            if code is not None:
                print(f"[done] exit={code} elapsed={(time.time() - start) / 60:.1f}m log={log_path}")
                return int(code)

            if deadline is not None and time.time() > deadline:
                print(f"[timeout] killing process group for {format_cmd(cmd)}")
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                except Exception:
                    proc.terminate()
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                    except Exception:
                        proc.kill()
                return 124

            time.sleep(max(5, heartbeat))
            elapsed = (time.time() - start) / 60.0
            last = tail_text(log_path, 1).strip()
            print(f"[heartbeat] {elapsed:.1f}m {log_path.name}: {last[:220]}")


def read_seed_rows(csv_path: Path, source: str) -> list[dict]:
    rows = []
    if not csv_path.exists():
        raise FileNotFoundError(csv_path)
    with csv_path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            seed = int(row["seed"])
            score = float(row["score"])
            rows.append({"seed": seed, "score": score, "source": source, "steps": row.get("steps", "")})
    return rows


def write_losing_seed_csv(paths: list[tuple[Path, str]], output: Path) -> dict:
    by_seed: dict[int, dict] = {}
    source_counts: dict[str, int] = {}
    for path, source in paths:
        rows = read_seed_rows(path, source)
        losses = [r for r in rows if float(r["score"]) < 0.0]
        source_counts[source] = len(losses)
        for row in losses:
            seed = int(row["seed"])
            # Keep the worst record if a seed appears twice.
            if seed not in by_seed or float(row["score"]) < float(by_seed[seed]["score"]):
                by_seed[seed] = row

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["seed", "score", "steps", "source"])
        writer.writeheader()
        for row in sorted(by_seed.values(), key=lambda r: int(r["seed"])):
            writer.writerow(row)
    return {"count": len(by_seed), "source_counts": source_counts, "path": str(output)}


def score_distribution(csv_path: Path) -> dict[str, int]:
    if not csv_path.exists():
        return {}
    dist: dict[str, int] = {}
    with csv_path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = str(float(row["score"]))
            dist[key] = dist.get(key, 0) + 1
    return dict(sorted(dist.items(), key=lambda kv: float(kv[0])))


def summarize_seed_csv(csv_path: Path, seed_start: int, seed_end: int) -> dict:
    if not csv_path.exists():
        return {}
    rows = []
    with csv_path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            seed = int(row["seed"])
            if seed_start <= seed <= seed_end:
                rows.append({"seed": seed, "score": float(row["score"]), "steps": float(row.get("steps") or 0.0)})
    if not rows:
        return {"episodes": 0, "seed_start": seed_start, "seed_end": seed_end}
    scores = [r["score"] for r in rows]
    steps = [r["steps"] for r in rows]
    return {
        "episodes": len(rows),
        "seed_start": seed_start,
        "seed_end": seed_end,
        "mean_score": sum(scores) / len(scores),
        "min_score": min(scores),
        "max_score": max(scores),
        "win_rate": sum(1 for s in scores if s > 0) / len(scores),
        "draw_win_rate": sum(1 for s in scores if s >= 0) / len(scores),
        "lose_rate": sum(1 for s in scores if s < 0) / len(scores),
        "mean_steps": sum(steps) / len(steps),
        "losing_seeds": [int(r["seed"]) for r in rows if r["score"] < 0],
    }


def first_seed_with_score(csv_path: Path, predicate) -> Optional[int]:
    if not csv_path.exists():
        return None
    with csv_path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            score = float(row["score"])
            if predicate(score):
                return int(row["seed"])
    return None


def budget_defaults(mode: str) -> dict:
    if mode == "smoke":
        return {
            "generations": 2,
            "pop_size": 24,
            "elite_size": 8,
            "score_elite_size": 4,
            "episodes": 2,
            "validation_top_k": 6,
            "validation_episodes": 6,
            "final_eval_episodes": 10,
            "fresh_audit_end": 1004,
            "post_audit_end": 9,
            "post_fresh_audit_end": 1004,
        }
    if mode == "small":
        return {
            "generations": 25,
            "pop_size": 128,
            "elite_size": 24,
            "score_elite_size": 12,
            "episodes": 6,
            "validation_top_k": 24,
            "validation_episodes": 48,
            "final_eval_episodes": 100,
            "fresh_audit_end": 1199,
            "post_audit_end": 199,
            "post_fresh_audit_end": 1199,
        }
    if mode == "large":
        return {
            "generations": 90,
            "pop_size": 256,
            "elite_size": 48,
            "score_elite_size": 28,
            "episodes": 10,
            "validation_top_k": 40,
            "validation_episodes": 128,
            "final_eval_episodes": 100,
            "fresh_audit_end": 1999,
            "post_audit_end": 999,
            "post_fresh_audit_end": 1999,
        }
    return {
        "generations": 60,
        "pop_size": 192,
        "elite_size": 36,
        "score_elite_size": 20,
        "episodes": 8,
        "validation_top_k": 32,
        "validation_episodes": 96,
        "final_eval_episodes": 100,
        "fresh_audit_end": 1999,
        "post_audit_end": 999,
        "post_fresh_audit_end": 1999,
    }


def apply_overrides(args, defaults: dict) -> dict:
    out = dict(defaults)
    for key in [
        "generations",
        "pop_size",
        "elite_size",
        "score_elite_size",
        "episodes",
        "validation_top_k",
        "validation_episodes",
        "final_eval_episodes",
        "fresh_audit_end",
        "post_audit_end",
        "post_fresh_audit_end",
    ]:
        val = getattr(args, key)
        if val is not None:
            out[key] = val
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--session-name", default="stage2_drawsafe_refine_v3")
    parser.add_argument("--start-genome", default="outputs/runs/stage2_attack_drawsafe_v2_g80/best_genome.pkl")
    parser.add_argument("--parent-audit-csv", default="outputs/evals/stage2_attack_drawsafe_v2_g80_seed0_999.csv")
    parser.add_argument("--parent-fresh-audit-csv", default=None)
    parser.add_argument("--parent-fresh-audit-json", default=None)
    parser.add_argument("--config", default="configs/neat_survival_aug_table_v6.cfg")
    parser.add_argument("--budget-mode", choices=["smoke", "small", "medium", "large"], default="medium")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=26100)
    parser.add_argument("--max-hours", type=float, default=12.0)
    parser.add_argument("--heartbeat", type=int, default=60)
    parser.add_argument("--fresh-audit-start", type=int, default=1000)
    parser.add_argument("--fresh-audit-end", type=int, default=None)
    parser.add_argument("--post-audit-start", type=int, default=0)
    parser.add_argument("--post-audit-end", type=int, default=None)
    parser.add_argument("--post-fresh-audit-start", type=int, default=1000)
    parser.add_argument("--post-fresh-audit-end", type=int, default=None)
    parser.add_argument("--generations", type=int, default=None)
    parser.add_argument("--pop-size", type=int, default=None)
    parser.add_argument("--elite-size", type=int, default=None)
    parser.add_argument("--score-elite-size", type=int, default=None)
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--validation-top-k", type=int, default=None)
    parser.add_argument("--validation-episodes", type=int, default=None)
    parser.add_argument("--final-eval-episodes", type=int, default=None)
    parser.add_argument("--hard-seed-ratio", type=float, default=0.40)
    parser.add_argument("--validation-hard-ratio", type=float, default=0.30)
    parser.add_argument("--validation-selection-mode", choices=["draw_safe", "balanced", "mean_score"], default="draw_safe")
    parser.add_argument("--max-lose-rate", type=float, default=0.08)
    parser.add_argument("--min-draw-win-rate", type=float, default=0.90)
    parser.add_argument("--min-win-rate", type=float, default=0.08)
    parser.add_argument("--lose-rate-penalty", type=float, default=2.4)
    parser.add_argument("--lose-rate-violation-penalty", type=float, default=9.0)
    parser.add_argument("--draw-win-bonus", type=float, default=0.25)
    parser.add_argument("--draw-win-violation-penalty", type=float, default=5.0)
    parser.add_argument("--win-rate-bonus", type=float, default=0.35)
    parser.add_argument("--win-rate-violation-penalty", type=float, default=4.0)
    parser.add_argument("--score-weight-selection", type=float, default=90.0)
    parser.add_argument("--novelty-weight", type=float, default=2.0)
    parser.add_argument("--league-opponents", nargs="*", default=[])
    parser.add_argument("--league-episodes", type=int, default=0)
    parser.add_argument("--league-weight", type=float, default=0.0)
    parser.add_argument("--league-win-bonus", type=float, default=0.4)
    parser.add_argument("--league-draw-win-bonus", type=float, default=0.1)
    parser.add_argument("--league-lose-penalty", type=float, default=1.2)
    parser.add_argument("--parent-paired-validation", action="store_true")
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
    parser.add_argument("--mutation-passes", type=int, default=1)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    budget = apply_overrides(args, budget_defaults(args.budget_mode))
    fresh_audit_end = int(budget["fresh_audit_end"])
    post_audit_end = int(budget["post_audit_end"])
    post_fresh_audit_end = int(budget["post_fresh_audit_end"])

    session_dir = ROOT / "outputs" / "refinement_sessions" / args.session_name
    session_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = session_dir / "logs"
    run_name = f"{args.session_name}_g{budget['generations']}"
    run_dir = ROOT / "outputs" / "runs" / run_name
    expected_final_eval = run_dir / f"final_eval_{budget['final_eval_episodes']}.json"
    start_genome = rel_or_abs(args.start_genome)
    parent_audit_csv = rel_or_abs(args.parent_audit_csv)
    config = rel_or_abs(args.config)
    fresh_prefix = ROOT / "outputs" / "evals" / f"{args.session_name}_parent_seed{args.fresh_audit_start}_{fresh_audit_end}"
    parent_fresh_csv = rel_or_abs(args.parent_fresh_audit_csv) if args.parent_fresh_audit_csv else fresh_prefix.with_suffix(".csv")
    parent_fresh_json_path = rel_or_abs(args.parent_fresh_audit_json) if args.parent_fresh_audit_json else fresh_prefix.with_suffix(".json")
    hard_seed_csv = session_dir / "hard_seeds_combined.csv"
    post_prefix = ROOT / "outputs" / "evals" / f"{run_name}_seed{args.post_audit_start}_{post_audit_end}"
    post_fresh_prefix = ROOT / "outputs" / "evals" / f"{run_name}_seed{args.post_fresh_audit_start}_{post_fresh_audit_end}"
    gif_path = ROOT / "outputs" / "gifs" / f"{run_name}_selected.gif"
    deadline = time.time() + args.max_hours * 3600 if args.max_hours and args.max_hours > 0 else None

    manifest = {
        "args": vars(args),
        "budget": budget,
        "run_name": run_name,
        "paths": {
            "session_dir": str(session_dir),
            "run_dir": str(run_dir),
            "start_genome": str(start_genome),
            "parent_audit_csv": str(parent_audit_csv),
            "fresh_parent_audit_prefix": str(fresh_prefix),
            "parent_fresh_audit_csv": str(parent_fresh_csv),
            "parent_fresh_audit_json": str(parent_fresh_json_path),
            "hard_seed_csv": str(hard_seed_csv),
            "post_audit_prefix": str(post_prefix),
            "post_fresh_audit_prefix": str(post_fresh_prefix),
            "gif": str(gif_path),
        },
    }
    write_json(session_dir / "manifest.json", manifest)

    fresh_cmd = [
        PYTHON,
        "scripts/seed_audit.py",
        "--genome",
        str(start_genome),
        "--seed-start",
        str(args.fresh_audit_start),
        "--seed-end",
        str(fresh_audit_end),
        "--output-prefix",
        str(fresh_prefix),
        "--workers",
        str(args.workers),
    ]

    train_cmd = [
        PYTHON,
        "scripts/refine_elite_neat.py",
        "--run-name",
        run_name,
        "--start-genome",
        str(start_genome),
        "--config",
        str(config),
        "--action-mode",
        "table",
        "--obs-mode",
        "augmented",
        "--fitness-route",
        "internal_attack",
        "--hard-seeds-csv",
        str(hard_seed_csv),
        "--hard-seed-ratio",
        str(args.hard_seed_ratio),
        "--validation-hard-ratio",
        str(args.validation_hard_ratio),
        "--validation-selection-mode",
        args.validation_selection_mode,
        "--max-lose-rate",
        str(args.max_lose_rate),
        "--min-draw-win-rate",
        str(args.min_draw_win_rate),
        "--min-win-rate",
        str(args.min_win_rate),
        "--lose-rate-penalty",
        str(args.lose_rate_penalty),
        "--lose-rate-violation-penalty",
        str(args.lose_rate_violation_penalty),
        "--draw-win-bonus",
        str(args.draw_win_bonus),
        "--draw-win-violation-penalty",
        str(args.draw_win_violation_penalty),
        "--win-rate-bonus",
        str(args.win_rate_bonus),
        "--win-rate-violation-penalty",
        str(args.win_rate_violation_penalty),
        "--generations",
        str(budget["generations"]),
        "--pop-size",
        str(budget["pop_size"]),
        "--elite-size",
        str(budget["elite_size"]),
        "--score-elite-size",
        str(budget["score_elite_size"]),
        "--workers",
        str(args.workers),
        "--episodes",
        str(budget["episodes"]),
        "--validation-top-k",
        str(budget["validation_top_k"]),
        "--validation-episodes",
        str(budget["validation_episodes"]),
        "--final-eval-episodes",
        str(budget["final_eval_episodes"]),
        "--seed",
        str(args.seed),
        "--mutation-passes",
        str(args.mutation_passes),
        "--score-weight-selection",
        str(args.score_weight_selection),
        "--novelty-weight",
        str(args.novelty_weight),
    ]
    if args.league_opponents:
        train_cmd.extend(["--league-opponents", *args.league_opponents])
        train_cmd.extend(["--league-episodes", str(args.league_episodes)])
        train_cmd.extend(["--league-weight", str(args.league_weight)])
        train_cmd.extend(["--league-win-bonus", str(args.league_win_bonus)])
        train_cmd.extend(["--league-draw-win-bonus", str(args.league_draw_win_bonus)])
        train_cmd.extend(["--league-lose-penalty", str(args.league_lose_penalty)])
    if args.parent_paired_validation:
        train_cmd.append("--parent-paired-validation")
        train_cmd.extend(["--parent-genome", str(start_genome)])
        if args.shared_validation_seeds:
            train_cmd.append("--shared-validation-seeds")
        train_cmd.extend(["--validation-buckets", str(args.validation_buckets)])
        if args.paired_require_all_buckets:
            train_cmd.append("--paired-require-all-buckets")
        train_cmd.extend(["--paired-min-mean-delta", str(args.paired_min_mean_delta)])
        train_cmd.extend(["--paired-min-win-delta", str(args.paired_min_win_delta)])
        train_cmd.extend(["--paired-min-draw-win-delta", str(args.paired_min_draw_win_delta)])
        train_cmd.extend(["--paired-max-lose-delta", str(args.paired_max_lose_delta)])
        train_cmd.extend(["--paired-mean-delta-weight", str(args.paired_mean_delta_weight)])
        train_cmd.extend(["--paired-win-delta-bonus", str(args.paired_win_delta_bonus)])
        train_cmd.extend(["--paired-draw-win-delta-bonus", str(args.paired_draw_win_delta_bonus)])
        train_cmd.extend(["--paired-lose-delta-penalty", str(args.paired_lose_delta_penalty)])

    refined_genome = run_dir / "best_genome.pkl"
    post_cmd = [
        PYTHON,
        "scripts/seed_audit.py",
        "--genome",
        str(refined_genome),
        "--seed-start",
        str(args.post_audit_start),
        "--seed-end",
        str(post_audit_end),
        "--output-prefix",
        str(post_prefix),
        "--workers",
        str(args.workers),
    ]
    post_fresh_cmd = [
        PYTHON,
        "scripts/seed_audit.py",
        "--genome",
        str(refined_genome),
        "--seed-start",
        str(args.post_fresh_audit_start),
        "--seed-end",
        str(post_fresh_audit_end),
        "--output-prefix",
        str(post_fresh_prefix),
        "--workers",
        str(args.workers),
    ]

    write_json(
        session_dir / "commands.json",
        {
            "fresh_parent_audit": fresh_cmd,
            "train": train_cmd,
            "post_audit": post_cmd,
            "post_fresh_audit": post_fresh_cmd,
        },
    )

    if args.dry_run:
        print(json.dumps(read_json(session_dir / "commands.json"), indent=2))
        return

    if args.parent_fresh_audit_csv:
        if not parent_fresh_csv.exists():
            raise SystemExit(f"--parent-fresh-audit-csv does not exist: {parent_fresh_csv}")
        if args.parent_fresh_audit_json and not parent_fresh_json_path.exists():
            raise SystemExit(f"--parent-fresh-audit-json does not exist: {parent_fresh_json_path}")
        print(f"[reuse] parent fresh audit csv={parent_fresh_csv}")
    else:
        code = run_cmd(
            fresh_cmd,
            ROOT,
            logs_dir / "fresh_parent_audit.log",
            heartbeat=args.heartbeat,
            deadline=deadline,
            skip_if=fresh_prefix.with_suffix(".json"),
            force=args.force,
        )
        if code:
            raise SystemExit(code)

    seed_summary = write_losing_seed_csv(
        [(parent_audit_csv, "parent_seed0_999"), (parent_fresh_csv, f"parent_seed{args.fresh_audit_start}_{fresh_audit_end}")],
        hard_seed_csv,
    )
    write_json(session_dir / "hard_seed_summary.json", seed_summary)

    if run_dir.exists() and (run_dir / "history.csv").exists() and not expected_final_eval.exists() and not args.force:
        raise SystemExit(
            f"Partial run directory exists without final eval: {run_dir}. "
            "Use a new --session-name, or pass --force if you intentionally want to append/re-run."
        )

    code = run_cmd(
        train_cmd,
        ROOT,
        logs_dir / "train.log",
        heartbeat=args.heartbeat,
        deadline=deadline,
        skip_if=expected_final_eval,
        force=args.force,
    )
    if code:
        raise SystemExit(code)

    for cmd, log_name, done in [
        (post_cmd, "post_audit.log", post_prefix.with_suffix(".json")),
        (post_fresh_cmd, "post_fresh_audit.log", post_fresh_prefix.with_suffix(".json")),
    ]:
        code = run_cmd(cmd, ROOT, logs_dir / log_name, heartbeat=args.heartbeat, deadline=deadline, skip_if=done, force=args.force)
        if code:
            raise SystemExit(code)

    selected_seed = first_seed_with_score(post_prefix.with_suffix(".csv"), lambda score: score > 0)
    if selected_seed is None:
        selected_seed = first_seed_with_score(post_fresh_prefix.with_suffix(".csv"), lambda score: score > 0)
    if selected_seed is None:
        selected_seed = first_seed_with_score(post_prefix.with_suffix(".csv"), lambda score: score == 0)
    if selected_seed is None:
        selected_seed = args.post_audit_start

    gif_cmd = [
        PYTHON,
        "scripts/make_eval_gif.py",
        "--genome",
        str(refined_genome),
        "--seed",
        str(selected_seed),
        "--output",
        str(gif_path),
        "--fps",
        "30",
        "--stride",
        "4",
    ]
    run_cmd(gif_cmd, ROOT, logs_dir / "gif.log", heartbeat=args.heartbeat, deadline=deadline, skip_if=gif_path, force=args.force)

    final_eval_path = expected_final_eval
    parent_audit_json = read_json(parent_audit_csv.with_suffix(".json"))
    parent_fresh_json = read_json(parent_fresh_json_path)
    parent_post_range = summarize_seed_csv(parent_audit_csv, args.post_audit_start, post_audit_end)
    parent_post_fresh_range = summarize_seed_csv(parent_fresh_csv, args.post_fresh_audit_start, post_fresh_audit_end)
    final_eval = read_json(final_eval_path)
    post_audit = read_json(post_prefix.with_suffix(".json"))
    post_fresh_audit = read_json(post_fresh_prefix.with_suffix(".json"))

    summary = {
        "session": args.session_name,
        "run_name": run_name,
        "hard_seeds": seed_summary,
        "parent_seed0_999": parent_audit_json,
        "parent_fresh": parent_fresh_json,
        "parent_post_range": parent_post_range,
        "parent_post_fresh_range": parent_post_fresh_range,
        "final_eval": final_eval,
        "post_seed_audit": post_audit,
        "post_fresh_seed_audit": post_fresh_audit,
        "post_score_distribution": score_distribution(post_prefix.with_suffix(".csv")),
        "post_fresh_score_distribution": score_distribution(post_fresh_prefix.with_suffix(".csv")),
        "selected_gif_seed": selected_seed,
        "paths": {
            "run_dir": str(run_dir),
            "best_genome": str(refined_genome),
            "final_eval": str(final_eval_path),
            "post_audit": str(post_prefix.with_suffix(".json")),
            "post_fresh_audit": str(post_fresh_prefix.with_suffix(".json")),
            "network": str(ROOT / "outputs" / "figures" / f"{run_name}_network.png"),
            "activation_chart": str(ROOT / "outputs" / "figures" / f"{run_name}_activation_counts.png"),
            "curves": str(ROOT / "outputs" / "figures" / run_name),
            "gif": str(gif_path),
        },
    }
    write_json(session_dir / "summary.json", summary)

    old_mean = float(parent_post_range.get("mean_score", parent_audit_json.get("mean_score", 0.0)))
    old_fresh_mean = float(parent_post_fresh_range.get("mean_score", parent_fresh_json.get("mean_score", 0.0)))
    new_mean = float(post_audit.get("mean_score", 0.0))
    fresh_mean = float(post_fresh_audit.get("mean_score", 0.0))
    diagnosis = [
        f"# Draw-Safe Refinement Summary: {args.session_name}",
        "",
        "No GA weights, GA conversion, or demonstration data were used.",
        "",
        "## Result",
        "",
        f"- Parent {args.post_audit_start}-{post_audit_end} mean score: `{old_mean}`",
        f"- Parent {args.post_fresh_audit_start}-{post_fresh_audit_end} mean score: `{old_fresh_mean}`",
        f"- Refined 0-{post_audit_end} mean score: `{new_mean}`",
        f"- Refined {args.post_fresh_audit_start}-{post_fresh_audit_end} mean score: `{fresh_mean}`",
        f"- Final 100-episode eval mean score: `{final_eval.get('mean_score')}`",
        f"- Final eval win/draw-win/lose: `{final_eval.get('win_rate')}` / `{final_eval.get('draw_win_rate')}` / `{final_eval.get('lose_rate')}`",
        f"- Selected GIF seed: `{selected_seed}`",
        "",
        "## Interpretation",
        "",
    ]
    if new_mean > old_mean and fresh_mean > old_fresh_mean:
        diagnosis.append("The refinement improved both matched seed ranges. This is a good candidate for full 0-1999 scale-up audit.")
    elif new_mean > old_mean or fresh_mean > old_fresh_mean:
        diagnosis.append("The refinement improved one matched seed range but not both. Keep both champions and compare with a wider audit before replacing the parent.")
    else:
        diagnosis.append("This pass did not improve the matched seed ranges. Revert to the parent champion and adjust selection pressure before scaling.")
    diagnosis.extend(
        [
            "",
            "## Artifacts",
            "",
            f"- Run directory: `{run_dir}`",
            f"- Best genome: `{refined_genome}`",
            f"- Audit 1: `{post_prefix.with_suffix('.json')}`",
            f"- Audit 2: `{post_fresh_prefix.with_suffix('.json')}`",
            f"- GIF: `{gif_path}`",
        ]
    )
    (session_dir / "diagnosis.md").write_text("\n".join(diagnosis) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))
    print(f"[summary] {session_dir / 'diagnosis.md'}")


if __name__ == "__main__":
    main()
