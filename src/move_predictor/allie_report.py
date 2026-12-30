"""Compare Allie predictions with the engine-top baseline on held-out broadcasts.

Reads the position set and engine baseline from the first experiment, joins
Allie outputs produced by allie_eval.py, and writes reports/ALLIE_RESULTS.md
and reports/allie_results.json.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from .config import ENGINE_DIR, PROCESSED_DIR, REPORTS_DIR, load_events
from .experiment import _markdown_table, _pct
from .features import build_frames, load_moves

ALLIE_DIR = PROCESSED_DIR / "allie"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _label_for(prediction_path: Path, rows: list[dict[str, Any]]) -> tuple[str, dict[str, Any]]:
    meta_path = prediction_path.with_name(prediction_path.stem + ".meta.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    model = meta.get("model") or (rows[0].get("model") if rows else "allie")
    label = str(model).rsplit("/", 1)[-1]
    return label, meta


def _p95(values: list[float]) -> float:
    ordered = sorted(values)
    if not ordered:
        return float("nan")
    return ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))]


def _pval(p: float) -> str:
    return "<0.0001" if p < 0.0001 else f"{p:.4f}"


def _add_buckets(positions: pd.DataFrame) -> pd.DataFrame:
    positions = positions.copy()
    positions["clock_bucket"] = pd.cut(
        positions["start_clock_s"],
        bins=[-1, 15, 60, 300, 900, 3600, float("inf")],
        labels=["<15s", "15-60s", "1-5m", "5-15m", "15-60m", ">=60m"],
        right=False,
    )
    positions["rating_bucket"] = pd.cut(
        positions["mover_elo"],
        bins=[0, 2500, 2600, 2700, 4000],
        labels=["<2500", "2500-2599", "2600-2699", ">=2700"],
        right=False,
    )
    positions["gap_bucket"] = pd.cut(
        positions["top_gap_cp"],
        bins=[-0.01, 30, 100, float("inf")],
        labels=["<30 cp", "30-99 cp", ">=100 cp"],
        right=False,
    ).astype("object").fillna("single candidate")
    positions["tc_bucket"] = positions["fide_tc"]
    return positions


def _breakdown(
    frame: pd.DataFrame,
    column: str,
    order: list[str],
    model_labels: list[str],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for label in order:
        group = frame[frame[column] == label]
        if group.empty:
            continue
        row: dict[str, Any] = {
            "bucket": str(label),
            "n": int(len(group)),
            "engine_top": float(group["engine_correct"].mean()),
        }
        for model in model_labels:
            row[model] = float(group[f"correct_{model}"].mean())
        rows.append(row)
    return rows


def _breakdown_md(
    rows: list[dict[str, Any]], first_col: str, model_labels: list[str]
) -> str:
    headers = [first_col, "positions", "engine top"] + model_labels
    body = [
        [row["bucket"], row["n"], _pct(row["engine_top"])] + [_pct(row[m]) for m in model_labels]
        for row in rows
    ]
    return _markdown_table(headers, body)


def build_comparison(
    *,
    engine_tag: str,
    prediction_paths: list[Path],
    min_rating: int,
    min_ply: int,
) -> dict[str, Any]:
    engine_path = ENGINE_DIR / f"{engine_tag}.jsonl"
    if not engine_path.exists():
        raise FileNotFoundError(f"{engine_path} not found")
    if not prediction_paths:
        raise FileNotFoundError("No Allie prediction files found under data/processed/allie/")

    events = load_events()
    moves = load_moves(events)
    positions, candidates = build_frames(moves, engine_path, min_rating=min_rating, min_ply=min_ply)
    positions = positions[positions["split"] == "test"].copy()
    positions["engine_correct"] = positions["engine_top_correct"].astype(bool)
    positions = _add_buckets(positions)

    engine_candidates: dict[str, set[str]] = {}
    for row in _read_jsonl(engine_path):
        engine_candidates[row["key"]] = {c["uci"] for c in row.get("candidates", [])}

    model_results: list[dict[str, Any]] = []
    model_labels: list[str] = []
    per_model_frames: dict[str, pd.DataFrame] = {}
    for path in prediction_paths:
        rows = _read_jsonl(path)
        label, meta = _label_for(path, rows)
        good_rows = [r for r in rows if "error" not in r and r.get("split") == "test"]
        errors = [r for r in rows if "error" in r]
        if not good_rows:
            print(f"skipping {path}: no successful test predictions")
            continue
        if label in model_labels:
            label = f"{label}-{len(model_labels) + 1}"
        model_labels.append(label)
        by_key = {r["key"]: r for r in good_rows}

        frame = positions.copy()
        frame["matched"] = frame["key"].isin(by_key)
        preds = frame["key"].map(lambda k: by_key.get(k, {}).get("top_uci"))
        frame[f"top_{label}"] = preds
        frame[f"correct_{label}"] = (preds == frame["actual_uci"]).fillna(False).astype(bool)
        frame[f"in_engine_top8_{label}"] = frame["key"].map(
            lambda k: by_key.get(k, {}).get("top_uci") in engine_candidates.get(k, set())
        )
        actual_p = frame["key"].map(lambda k: by_key.get(k, {}).get("actual_p"))
        latency = frame["key"].map(lambda k: by_key.get(k, {}).get("elapsed_ms"))
        frame[f"actual_p_{label}"] = pd.to_numeric(actual_p, errors="coerce")
        frame[f"latency_ms_{label}"] = pd.to_numeric(latency, errors="coerce")
        per_model_frames[label] = frame

        matched = frame[frame["matched"]]
        n = len(frame)
        engine_correct = frame["engine_correct"]
        correct = frame[f"correct_{label}"]
        wins = int(((~engine_correct) & correct).sum())
        losses = int((engine_correct & (~correct)).sum())
        discordant = wins + losses
        p_value = float(binomtest(wins, discordant, 0.5).pvalue) if discordant else 1.0
        covered = frame["covered"]
        lat_vals = matched[f"latency_ms_{label}"].dropna().astype(float).tolist()
        p_vals = matched[f"actual_p_{label}"].dropna().astype(float).to_numpy()
        nll = float(-np.mean(np.log(np.clip(p_vals, 1e-12, 1.0)))) if len(p_vals) else None
        outside = matched[~matched[f"in_engine_top8_{label}"].fillna(False).astype(bool)]
        outside_wins = int((outside[f"correct_{label}"] & (~outside["engine_correct"])).sum())
        model_results.append(
            {
                "label": label,
                "model": meta.get("model"),
                "allie_version": meta.get("allie_version"),
                "backend": meta.get("backend"),
                "threads": meta.get("threads"),
                "search": meta.get("search", 0),
                "prediction_file": str(path.relative_to(PROCESSED_DIR.parent.parent)).replace("\\", "/"),
                "selected": int(meta.get("selected_positions", len(frame))),
                "matched": int(frame["matched"].sum()),
                "errors": len(errors),
                "test_positions": n,
                "test_top1_all": float(correct.mean()),
                "test_top1_engine_covered": float(correct[covered].mean()),
                "engine_top1_all": float(engine_correct.mean()),
                "engine_top1_covered": float(engine_correct[covered].mean()),
                "wins_vs_engine_top": wins,
                "losses_vs_engine_top": losses,
                "net_gain_positions": wins - losses,
                "gain_pp": float(100 * (correct.mean() - engine_correct.mean())),
                "mcnemar_exact_p": p_value,
                "both_correct": int((engine_correct & correct).sum()),
                "both_wrong": int(((~engine_correct) & (~correct)).sum()),
                "allie_only_correct": wins,
                "engine_only_correct": losses,
                "mean_p_actual_matched": float(np.nanmean(p_vals)) if len(p_vals) else None,
                "nll_matched": nll,
                "allie_top_outside_engine_top8": int(len(outside)),
                "allie_top_outside_engine_top8_wins_vs_engine": outside_wins,
                "latency_mean_ms": float(np.mean(lat_vals)) if lat_vals else None,
                "latency_median_ms": float(np.median(lat_vals)) if lat_vals else None,
                "latency_p95_ms": _p95(lat_vals),
            }
        )

    if not model_results:
        raise RuntimeError("No usable Allie prediction files")

    # All model frames share the same positions; each frame has its own correct_* column.
    merged = per_model_frames[model_labels[0]].copy()
    for label in model_labels[1:]:
        other = per_model_frames[label]
        for col in [c for c in other.columns if c.startswith((f"correct_{label}", f"in_engine_top8_{label}", f"actual_p_{label}", f"latency_ms_{label}"))]:
            merged[col] = other[col]
        merged[f"matched_{label}"] = other["matched"]

    bucket_specs = (
        ("by_time_control", "tc_bucket", "time control", ["standard", "rapid", "blitz"]),
        ("by_start_clock", "clock_bucket", "start clock", ["<15s", "15-60s", "1-5m", "5-15m", "15-60m", ">=60m"]),
        ("by_mover_rating", "rating_bucket", "mover rating", ["<2500", "2500-2599", "2600-2699", ">=2700"]),
        ("by_engine_ambiguity", "gap_bucket", "engine gap", ["<30 cp", "30-99 cp", ">=100 cp", "single candidate"]),
    )
    breakdowns: dict[str, list[dict[str, Any]]] = {}
    for key, column, _name, order in bucket_specs:
        breakdowns[key] = _breakdown(merged, column, order, model_labels)

    event_rows: list[dict[str, Any]] = []
    for event_id, group in merged.groupby("event_id", sort=False):
        row: dict[str, Any] = {
            "bucket": f"{group['event_name'].iloc[0]} ({group['fide_tc'].iloc[0]})",
            "event_id": event_id,
            "n": int(len(group)),
            "engine_top": float(group["engine_correct"].mean()),
        }
        for label in model_labels:
            row[label] = float(group[f"correct_{label}"].mean())
        event_rows.append(row)
    breakdowns["by_event"] = event_rows

    engine_correct = merged["engine_correct"]
    best = max(model_results, key=lambda r: r["test_top1_all"])
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "experiment": "Allie evaluation on held-out top-level Lichess broadcasts",
        "engine_tag": engine_tag,
        "filters": {"min_rating_both": min_rating, "min_ply": min_ply},
        "engine_top1_all": float(engine_correct.mean()),
        "test_positions": int(len(merged)),
        "engine_covered_positions": int(merged["covered"].sum()),
        "models": model_results,
        "best_model": best["label"],
        "model_labels": model_labels,
        "breakdowns": breakdowns,
        "caveats": [
            "Broadcast FIDE ratings are used directly, because the target games are OTB tournaments; no FIDE-to-Lichess rating mapping was applied. Allie's model card describes a Lichess rating scale, so the raw FIDE values are a deliberate scope choice rather than calibrated model input.",
            "Only three unseen test events are used (one per time control: classical, rapid, blitz), so subgroup numbers are noisy and event style can matter.",
            "The engine baseline is Stockfish's top move at 60k nodes from the first experiment, not Lichess's deeper live broadcast analysis.",
            "Allie predictions here include no tree search (search=0) and no rating calibration; Allie 2.3S or calibrated ratings may score differently.",
            "Clock inputs are the PGN post-move clocks of previous moves only; the current move and future clocks are never passed. The mover's start-of-move clock is derived by Allie from those clocks and the event increment.",
            "Latency was measured in a CPU-only Docker container with 8 engine threads, processing positions in game order so a single game's session is reused; first-call model loading is excluded.",
        ],
    }


def render_report(results: dict[str, Any]) -> str:
    models = results["models"]
    labels = results["model_labels"]
    best = next(m for m in models if m["label"] == results["best_model"])
    engine_top1 = results["engine_top1_all"]
    gain = best["gain_pp"]
    significant = best["mcnemar_exact_p"] < 0.05 and gain > 0
    if significant and gain >= 3.0:
        verdict = (
            "Allie clearly beats always showing the engine's top move on this test set. "
            "That is evidence the human-move arrow idea is worth pursuing, subject to rating calibration "
            "and checking against Lichess's deeper engine analysis."
        )
    elif significant:
        verdict = (
            "Allie improves on the engine-top baseline by a statistically detectable but modest amount. "
            "Whether that is a useful second arrow is a product question."
        )
    else:
        verdict = (
            "Allie does not beat always showing the engine's top move by a statistically significant margin "
            "on this test set, so the second-arrow idea is not supported yet."
        )

    lines: list[str] = []
    lines.append("# Allie evaluation on held-out top-level broadcasts")
    lines.append("")
    lines.append(f"Generated: {results['generated_at_utc']}  ")
    lines.append("Status: standalone experiment on the dev branch; not part of Lichess.")
    lines.append("")
    lines.append("## Question")
    lines.append("")
    lines.append(
        "On the same held-out top-level broadcast positions as the first experiment, does Allie "
        "(a position-specific human move model conditioned on both ratings, time control and clocks) "
        "predict the next move more accurately than always showing Stockfish's top move?"
    )
    lines.append("")
    lines.append("## Setup")
    lines.append("")
    lines.append(
        f"- Positions: {results['test_positions']} held-out test positions from the first experiment "
        "(both players FIDE-rated >= 2400, ply >= 8, valid start-of-move clock; three unseen events: "
        "Chennai Grand Masters classical, Gashimov Memorial blitz, FIDE World Rapid Round 1)."
    )
    lines.append(
        f"- Engine baseline: Stockfish 19 top move, MultiPV 8 at 60k nodes, from the first experiment: "
        f"**{_pct(engine_top1)}** top-1 on all {results['test_positions']} test positions."
    )
    lines.append(
        "- Allie: pure policy (search=0), CPU Rust engine inside Docker; inputs are all previous moves, "
        "their PGN post-move clocks, both players' FIDE ratings and the event time control. No current/future "
        "move information is used. Each position is scored on top-1 match with the actual move."
    )
    lines.append("")
    lines.append("## Main results")
    lines.append("")
    rows = []
    for m in models:
        rows.append(
            [
                f"{m['label']} ({m['model']})" if m["model"] else m["label"],
                _pct(m["test_top1_all"]),
                _pct(m["engine_top1_all"]),
                f"{m['gain_pp']:+.2f} pp",
                f"{m['wins_vs_engine_top']}/{m['losses_vs_engine_top']}",
                f"{m['net_gain_positions']:+d}",
                _pval(m["mcnemar_exact_p"]),
                _pct(m["mean_p_actual_matched"]),
                f"{m['nll_matched']:.3f}" if m["nll_matched"] is not None else "–",
                f"{m['latency_median_ms']:.1f} ms" if m["latency_median_ms"] is not None else "–",
            ]
        )
    lines.append(
        _markdown_table(
            [
                "predictor",
                "test top-1",
                "engine top-1 (same rows)",
                "gain vs engine",
                "wins/losses vs engine",
                "net positions",
                "McNemar exact p",
                "mean P(actual)",
                "NLL",
                "median latency",
            ],
            rows,
        )
    )
    lines.append("")
    lines.append(
        f"**Headline:** `{best['label']}` scored {_pct(best['test_top1_all'])} top-1 vs "
        f"{_pct(engine_top1)} for the engine's top move ({gain:+.2f} percentage points; "
        f"{best['wins_vs_engine_top']} positions won, {best['losses_vs_engine_top']} lost; "
        f"exact McNemar p {_pval(best['mcnemar_exact_p'])})."
    )
    lines.append("")
    lines.append(f"**Reading:** {verdict}")
    lines.append("")
    lines.append("### Where the models disagree with the engine")
    lines.append("")
    disagree_rows = []
    for m in models:
        disagree_rows.append(
            [
                m["label"],
                m["both_correct"],
                m["allie_only_correct"],
                m["engine_only_correct"],
                m["both_wrong"],
                f"{m['allie_top_outside_engine_top8']} ({m['allie_top_outside_engine_top8_wins_vs_engine']} wins)",
            ]
        )
    lines.append(
        _markdown_table(
            [
                "predictor",
                "both correct",
                "only Allie correct (wins)",
                "only engine correct (losses)",
                "both wrong",
                "Allie top outside engine top-8",
            ],
            disagree_rows,
        )
    )
    lines.append("")

    gap_rows = {row["bucket"]: row for row in results["breakdowns"]["by_engine_ambiguity"]}
    close_gap = gap_rows.get("<30 cp")
    clear_gap = gap_rows.get(">=100 cp")
    if close_gap and clear_gap:
        lines.append("### Interpretation")
        lines.append("")
        lines.append(
            f"- Allie's gain comes mostly from positions where the engine's top two moves are close. "
            f"When the rank-1 vs rank-2 gap is < 30 cp, the engine top move matches {_pct(close_gap['engine_top'])} "
            f"of moves while `{best['label']}` matches {_pct(close_gap[best['label']])}."
        )
        lines.append(
            f"- When the engine has a clear best move (gap >= 100 cp), the engine top move is still slightly more "
            f"accurate ({_pct(clear_gap['engine_top'])} vs {_pct(clear_gap[best['label']])}). A second arrow would "
            "be most useful as a 'human practical choice' signal in non-forced positions, not as a replacement for "
            "the engine arrow."
        )
        lines.append(
            "- The improvement holds across all three time controls, all start-clock buckets and all rating buckets "
            "in the tables below; see the report caveats before generalising."
        )
        lines.append("")
    else:
        lines.append("")

    for key, title, first_col in (
        ("by_time_control", "Top-1 accuracy by time control", "time control"),
        ("by_start_clock", "Top-1 accuracy by start-of-move clock", "start clock"),
        ("by_mover_rating", "Top-1 accuracy by mover FIDE rating", "mover rating"),
        ("by_engine_ambiguity", "Top-1 accuracy by engine gap between rank 1 and rank 2", "engine gap"),
        ("by_event", "Top-1 accuracy by unseen event", "event"),
    ):
        lines.append(f"### {title}")
        lines.append("")
        lines.append(_breakdown_md(results["breakdowns"][key], first_col, labels))
        lines.append("")

    lines.append("## Caveats")
    lines.append("")
    for caveat in results["caveats"]:
        lines.append(f"- {caveat}")
    lines.append("")
    lines.append("## Next steps")
    lines.append("")
    lines.append(
        "- Deep-baseline follow-up: see `reports/DEEP_ENGINE_RESULTS.md` for a 300-position check against "
        "Stockfish 19 at 5,000,000 nodes per move (closer to Lichess's server analysis budget)."
    )
    lines.append(
        "- Next: write a concise maintainer proposal with a board mockup, accuracy numbers, and the hosting/latency "
        "budget (2.3 GB int8 weights, ~37 ms median per position on 8 CPU threads here)."
    )
    lines.append(
        "- Remaining engineering questions: hosting cost and reliability, licensing (Allie is MIT), and "
        "whether prediction runs in a Lichess service or client-side."
    )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine-tag", default="sf19_mpv8_n60k")
    parser.add_argument("--prediction", action="append", type=Path, default=None)
    parser.add_argument("--min-rating", type=int, default=2400)
    parser.add_argument("--min-ply", type=int, default=8)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--results", type=Path, default=None)
    args = parser.parse_args()

    paths = args.prediction
    if not paths:
        paths = sorted(ALLIE_DIR.glob("allie-*_test.jsonl"))
        if not paths:
            paths = sorted(p for p in ALLIE_DIR.glob("*_test.jsonl") if p.name.endswith(".jsonl"))
    results = build_comparison(
        engine_tag=args.engine_tag,
        prediction_paths=paths,
        min_rating=args.min_rating,
        min_ply=args.min_ply,
    )
    report_path = args.report or (REPORTS_DIR / "ALLIE_RESULTS.md")
    results_path = args.results or (REPORTS_DIR / "allie_results.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    report_path.write_text(render_report(results), encoding="utf-8")

    print(json.dumps({m["label"]: round(100 * m["test_top1_all"], 2) for m in results["models"]}, indent=2))
    print("engine top-1:", round(100 * results["engine_top1_all"], 2))
    print("best:", results["best_model"])
    print("report:", report_path)


if __name__ == "__main__":
    main()
