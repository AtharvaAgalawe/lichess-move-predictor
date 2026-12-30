"""Compare Allie against a deeper Stockfish baseline on a sample of held-out positions.

Lichess's broadcast study data shows server analysis at 5,000,000 nodes per move
(Stockfish 19), while the first experiment's engine baseline used 60,000 nodes.
This module samples held-out test positions per event, runs Stockfish 19 at a
deeper node budget, and compares:

  - Stockfish 60k nodes (shallow baseline from experiment 1)
  - Stockfish 5M nodes (deep baseline, closer to Lichess server analysis)
  - cached Allie 2.2 / Allie 2.3 predictions on the same positions

Usage:
  python -m move_predictor.deep_baseline run [--per-event 100 --nodes 5000000 ...]
  python -m move_predictor.deep_baseline report [--deep-tag deep_sf19_mpv1_n5m_s100]
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import chess
import chess.engine
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from tqdm import tqdm

from .analyse import DEFAULT_STOCKFISH, EngineCache
from .config import ENGINE_DIR, PROCESSED_DIR, REPORTS_DIR, TOOLS_DIR, load_events
from .allie_report import _pval
from .experiment import _markdown_table, _pct

ALLIE_DIR = PROCESSED_DIR / "allie"
DEFAULT_DEEP_TAG = "deep_sf19_mpv1_n5m_s100"
DEFAULT_SHALLOW_TAG = "sf19_mpv8_n60k"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _event_split_map() -> dict[str, str]:
    return {e.id: e.split for e in load_events()}


def sample_positions(
    engine_tag: str, *, per_event: int, seed: int
) -> list[dict[str, Any]]:
    """Deterministically sample up to `per_event` held-out test positions per test event."""
    split_by_event = _event_split_map()
    by_event: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in _read_jsonl(ENGINE_DIR / f"{engine_tag}.jsonl"):
        if split_by_event.get(row["event_id"]) == "test":
            by_event[row["event_id"]].append(row)

    rng = random.Random(seed)
    sample: list[dict[str, Any]] = []
    for event_id in sorted(by_event):
        pool = sorted(by_event[event_id], key=lambda r: r["key"])
        k = min(per_event, len(pool))
        sample.extend(rng.sample(pool, k))
    sample.sort(key=lambda r: r["key"])
    return sample


def run_deep(
    *,
    engine_tag: str,
    per_event: int,
    seed: int,
    nodes: int,
    threads: int,
    hash_mb: int,
    tag: str,
    stockfish: Path,
    force: bool,
) -> Path:
    if not stockfish.exists():
        raise FileNotFoundError(f"Stockfish not found at {stockfish}; run download_stockfish first")
    sample = sample_positions(engine_tag, per_event=per_event, seed=seed)
    if not sample:
        raise RuntimeError("No test positions selected")
    counts = pd.Series([r["event_id"] for r in sample]).value_counts().to_dict()
    print(f"sample: {len(sample)} positions ({counts})", flush=True)

    out_path = ENGINE_DIR / f"{tag}.jsonl"
    if force and out_path.exists():
        out_path.unlink()
    cache = EngineCache(out_path)
    todo = [row for row in sample if row["key"] not in cache.keys]
    print(f"cache {out_path.name}: {len(sample) - len(todo)} done, {len(todo)} to run", flush=True)

    if todo:
        engine = chess.engine.SimpleEngine.popen_uci(str(stockfish))
        latencies: list[float] = []
        try:
            engine.configure({"Threads": threads, "Hash": hash_mb})
            started = time.perf_counter()
            with tqdm(total=len(todo), unit="pos") as progress:
                for index, row in enumerate(todo, start=1):
                    board = chess.Board(row["fen"])
                    t0 = time.perf_counter()
                    infos = engine.analyse(board, chess.engine.Limit(nodes=nodes), multipv=1)
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    latencies.append(elapsed_ms)
                    info = infos[0]
                    pv = info.get("pv") or []
                    if not pv:
                        raise RuntimeError(f"No PV returned for {row['key']}")
                    score = info["score"].pov(board.turn)
                    cache.add(
                        {
                            "key": row["key"],
                            "event_id": row["event_id"],
                            "fen": row["fen"],
                            "actual_uci": row["actual_uci"],
                            "top_uci": pv[0].uci(),
                            "score_cp": int(score.score(mate_score=10000)),
                            "mate": score.mate(),
                            "depth": info.get("depth"),
                            "seldepth": info.get("seldepth"),
                            "nodes": info.get("nodes"),
                            "nodes_limit": nodes,
                            "elapsed_ms": round(elapsed_ms, 2),
                        }
                    )
                    progress.update(1)
                    if index % 10 == 0 or index == len(todo):
                        elapsed = time.perf_counter() - started
                        rate = index / elapsed
                        eta = (len(todo) - index) / rate if rate else 0.0
                        print(
                            f"  {index}/{len(todo)} ({rate:.3f} pos/s; median {statistics.median(latencies):.0f} ms; "
                            f"ETA {eta / 60:.1f} min)",
                            flush=True,
                        )
        finally:
            engine.quit()
            cache.close()
        if latencies:
            print(
                f"deep analysis done: mean {statistics.mean(latencies):.0f} ms, median {statistics.median(latencies):.0f} ms, "
                f"p95 {sorted(latencies)[min(len(latencies) - 1, int(0.95 * len(latencies)))]:.0f} ms per position",
                flush=True,
            )
    else:
        cache.close()
        print("nothing to analyse; cache complete", flush=True)
    return out_path


def _allie_files() -> list[Path]:
    paths = sorted(ALLIE_DIR.glob("allie-*_test.jsonl"))
    if not paths:
        paths = sorted(ALLIE_DIR.glob("*_test.jsonl"))
    return paths


def _compare(base: pd.Series, other: pd.Series) -> dict[str, Any]:
    wins = int(((~base) & other).sum())
    losses = int((base & (~other)).sum())
    discordant = wins + losses
    p = float(binomtest(wins, discordant, 0.5).pvalue) if discordant else 1.0
    return {"wins": wins, "losses": losses, "net": wins - losses, "p": p, "discordant": discordant}


def build_report(
    *,
    shallow_tag: str,
    deep_tag: str,
    prediction_paths: list[Path],
    report_path: Path | None,
    results_path: Path | None,
) -> dict[str, Any]:
    shallow = {r["key"]: r for r in _read_jsonl(ENGINE_DIR / f"{shallow_tag}.jsonl")}
    deep_path = ENGINE_DIR / f"{deep_tag}.jsonl"
    deep_rows = _read_jsonl(deep_path)
    deep = {r["key"]: r for r in deep_rows}
    keys = sorted(deep.keys())
    if not keys:
        raise RuntimeError(f"{deep_path} is empty")
    deep_nodes_limit = int(deep_rows[0]["nodes_limit"]) if "nodes_limit" in deep_rows[0] else None

    allie: dict[str, dict[str, dict[str, Any]]] = {}
    allie_labels: list[str] = []
    for path in prediction_paths:
        rows = _read_jsonl(path)
        good = [r for r in rows if "error" not in r and r["key"] in deep]
        if not good:
            continue
        label = str(good[0].get("model", path.stem)).rsplit("/", 1)[-1]
        if label in allie:
            label = f"{label}-{len(allie_labels) + 1}"
        allie_labels.append(label)
        allie[label] = {r["key"]: r for r in good}

    records: list[dict[str, Any]] = []
    for key in keys:
        srow, drow = shallow[key], deep[key]
        meta = next((allie[label][key] for label in allie_labels if key in allie[label]), {})
        candidates = sorted(srow.get("candidates", []), key=lambda c: c["rank"])
        gap = (
            max(0.0, float(candidates[0]["score_cp"] - candidates[1]["score_cp"]))
            if len(candidates) >= 2
            else float("nan")
        )
        shallow_top = next((c["uci"] for c in candidates if c["rank"] == 1), None)
        rec = {
            "key": key,
            "event_id": srow["event_id"],
            "event_name": meta.get("event_name"),
            "fide_tc": meta.get("fide_tc"),
            "actual_uci": drow["actual_uci"],
            "top_gap_cp": gap,
            "shallow_60k": shallow_top,
            "deep_5m": drow["top_uci"],
            "deep_elapsed_ms": float(drow.get("elapsed_ms") or 0.0),
        }
        if srow.get("actual_uci") != drow.get("actual_uci"):
            raise ValueError(f"actual move mismatch for {key}")
        for label in allie_labels:
            rec[f"top_{label}"] = allie[label].get(key, {}).get("top_uci")
            rec[f"elapsed_{label}"] = allie[label].get(key, {}).get("elapsed_ms")
        records.append(rec)

    df = pd.DataFrame(records)
    predictors = ["shallow_60k", "deep_5m"] + allie_labels
    for pred in predictors:
        col = "shallow_60k" if pred == "shallow_60k" else "deep_5m" if pred == "deep_5m" else f"top_{pred}"
        df[f"correct_{pred}"] = (df[col] == df["actual_uci"]).fillna(False).astype(bool)

    # Breakdowns.
    df["gap_bucket"] = pd.cut(
        df["top_gap_cp"], bins=[-0.01, 30, 100, float("inf")], labels=["<30 cp", "30-99 cp", ">=100 cp"], right=False
    ).astype("object").fillna("single candidate")
    event_names = {e.id: e.name for e in load_events()}
    df["event_label"] = df["event_id"].map(lambda eid: f"{event_names.get(eid, eid)} ({df.loc[df.event_id == eid, 'fide_tc'].iloc[0]})")

    def breakdown(column: str, order: list[str]) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for value in order:
            group = df[df[column] == value]
            if group.empty:
                continue
            row: dict[str, Any] = {"bucket": str(value), "n": int(len(group))}
            for pred in predictors:
                row[pred] = float(group[f"correct_{pred}"].mean())
            rows.append(row)
        return rows

    gap_order = ["<30 cp", "30-99 cp", ">=100 cp", "single candidate"]
    event_order = [f"{event_names[e.id]} ({e.fide_tc})" for e in load_events() if e.split == "test"]
    breakdowns = {
        "by_engine_gap": breakdown("gap_bucket", gap_order),
        "by_event": breakdown("event_label", event_order),
    }

    shallow_correct = df["correct_shallow_60k"]
    deep_correct = df["correct_deep_5m"]
    deep_vs_shallow = _compare(shallow_correct, deep_correct)

    model_rows: list[dict[str, Any]] = []
    for pred in predictors:
        correct = df[f"correct_{pred}"]
        vs_deep = _compare(deep_correct, correct)
        vs_shallow = _compare(shallow_correct, correct)
        model_rows.append(
            {
                "predictor": pred,
                "top1": float(correct.mean()),
                "vs_deep_gain_pp": float(100 * (correct.mean() - deep_correct.mean())),
                "vs_deep_wins": vs_deep["wins"],
                "vs_deep_losses": vs_deep["losses"],
                "vs_deep_net": vs_deep["net"],
                "vs_deep_p": vs_deep["p"],
                "vs_shallow_gain_pp": float(100 * (correct.mean() - shallow_correct.mean())),
                "vs_shallow_wins": vs_shallow["wins"],
                "vs_shallow_losses": vs_shallow["losses"],
                "vs_shallow_net": vs_shallow["net"],
                "vs_shallow_p": vs_shallow["p"],
            }
        )

    directed_different = int((df["shallow_60k"] != df["deep_5m"]).sum())
    deep_latencies = df["deep_elapsed_ms"].astype(float).tolist()
    allie_metrics = {}
    for label in allie_labels:
        lat = pd.to_numeric(df[f"elapsed_{label}"], errors="coerce").dropna().astype(float).tolist()
        allie_metrics[label] = {
            "latency_mean_ms": float(np.mean(lat)) if lat else None,
            "latency_median_ms": float(np.median(lat)) if lat else None,
        }

    best_allie = max(allie_labels, key=lambda l: float(df[f"correct_{l}"].mean())) if allie_labels else None
    best_row = next(r for r in model_rows if r["predictor"] == best_allie) if best_allie else None
    deep_row = next(r for r in model_rows if r["predictor"] == "deep_5m")
    shallow_row = next(r for r in model_rows if r["predictor"] == "shallow_60k")

    results = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "experiment": "Allie vs deeper Stockfish baseline",
        "shallow_tag": shallow_tag,
        "deep_tag": deep_tag,
        "sample_positions": int(len(df)),
        "sample_event_counts": {str(k): int(v) for k, v in df["event_id"].value_counts().items()},
        "sample_keys": keys,
        "deep_engine": {
            "source": (TOOLS_DIR / "stockfish" / "SOURCE.txt").read_text(encoding="utf-8").splitlines()[0]
            if (TOOLS_DIR / "stockfish" / "SOURCE.txt").exists()
            else None,
            "nodes_limit": deep_nodes_limit,
            "latency_mean_ms": float(np.mean(deep_latencies)),
            "latency_median_ms": float(np.median(deep_latencies)),
        },
        "allie_metrics": allie_metrics,
        "models": model_rows,
        "deep_vs_shallow": {
            "disagreements": directed_different,
            **deep_vs_shallow,
            "gain_pp": float(100 * (deep_correct.mean() - shallow_correct.mean())),
        },
        "best_allie": best_allie,
        "best_vs_deep": best_row,
        "breakdowns": breakdowns,
        "caveats": [
            f"The deep baseline is run on a deterministic sample of {len(df)} held-out test positions "
            f"({len(df) // 3 if len(df) % 3 == 0 else 'roughly equal'} per test event), not all 7,896; subgroup numbers are small.",
            "The deep baseline is Stockfish 19 at "
            f"{deep_nodes_limit:,} nodes per move, MultiPV 1, local 12-thread CPU. "
            "Lichess broadcast study data reports 5,000,000 nodes/move server analysis; exact threads/hash differ."
            if deep_nodes_limit is not None
            else "The deep baseline is Stockfish 19, MultiPV 1, local 12-thread CPU; node limit not recorded.",
            "Allie predictions are the cached pure-policy (search=0) predictions from the previous experiment, using raw FIDE ratings.",
            "Allie 2.2/2.3 latency was measured in the earlier Docker run; deep Stockfish latency is measured locally while running the sample.",
        ],
    }

    report_path = report_path or (REPORTS_DIR / "DEEP_ENGINE_RESULTS.md")
    results_path = results_path or (REPORTS_DIR / "deep_engine_results.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    report_path.write_text(_render(results, df), encoding="utf-8")
    return results


def _render(results: dict[str, Any], df: pd.DataFrame) -> str:
    models = {r["predictor"]: r for r in results["models"]}
    deep_row = models["deep_5m"]
    shallow_row = models["shallow_60k"]
    best = results["best_vs_deep"]
    best_label = results["best_allie"]
    n = results["sample_positions"]
    deep = results["deep_engine"]

    nodes_limit = deep.get("nodes_limit")

    def label(pred: str) -> str:
        if pred == "shallow_60k":
            return "Stockfish 19, 60k nodes (experiment 1 baseline)"
        if pred == "deep_5m":
            return f"Stockfish 19, {nodes_limit:,} nodes (deep baseline)" if nodes_limit else "Stockfish 19 (deep baseline)"
        return pred

    lines: list[str] = []
    lines.append("# Allie vs deeper Stockfish baseline")
    lines.append("")
    lines.append(f"Generated: {results['generated_at_utc']}  ")
    lines.append("Status: standalone experiment on the dev branch; not part of Lichess.")
    lines.append("")
    lines.append("## Question")
    lines.append("")
    lines.append(
        "The first Allie comparison used a 60k-node Stockfish top-move baseline, while Lichess's "
        "broadcast study data reports server analysis at 5,000,000 nodes per move. On a held-out "
        "sample, does Allie still beat a 5M-node Stockfish top-move baseline?"
    )
    lines.append("")
    lines.append("## Setup")
    lines.append("")
    counts = results.get("sample_event_counts", {})
    count_values = list(counts.values())
    if count_values and len(set(count_values)) == 1:
        sample_text = f"{count_values[0]} per unseen test event"
    else:
        sample_text = "counts per event: " + ", ".join(f"{k}: {v}" for k, v in counts.items())
    lines.append(
        f"- Sample: {n} held-out test positions ({sample_text}) across Chennai Grand Masters (classical), "
        "Gashimov Memorial (blitz) and FIDE World Rapid Round 1 (rapid), sampled deterministically with seed 42."
    )
    nodes_text = f"{nodes_limit:,}" if isinstance(nodes_limit, int) else "N/A"
    lines.append(
        f"- Deep baseline: {deep.get('source') or 'Stockfish 19'}, {nodes_text} nodes per position, "
        f"MultiPV 1, local CPU (12 threads); median latency {deep['latency_median_ms']:.0f} ms/position."
    )
    lines.append(
        "- Predictors compared on the same positions: Stockfish 60k top move (experiment 1), Stockfish deep top move, "
        "and cached Allie 2.2 / Allie 2.3 pure-policy predictions (raw FIDE ratings, clocks, time control)."
    )
    lines.append("")
    lines.append("## Main results")
    lines.append("")
    rows = []
    for pred in ["shallow_60k", "deep_5m"] + [r["predictor"] for r in results["models"] if r["predictor"] not in {"shallow_60k", "deep_5m"}]:
        m = models[pred]
        rows.append(
            [
                label(pred),
                _pct(m["top1"]),
                f"{m['vs_deep_gain_pp']:+.2f} pp",
                f"{m['vs_deep_wins']}/{m['vs_deep_losses']}",
                f"{m['vs_deep_net']:+d}",
                _pval(m["vs_deep_p"]),
                f"{m['vs_shallow_gain_pp']:+.2f} pp",
            ]
        )
    lines.append(
        _markdown_table(
            ["predictor", "sample top-1", "gain vs deep 5M", "wins/losses vs deep 5M", "net vs deep", "McNemar p vs deep", "gain vs shallow 60k"],
            rows,
        )
    )
    lines.append("")
    gain = best["vs_deep_gain_pp"]
    p = best["vs_deep_p"]
    significant = p < 0.05 and gain > 0
    lines.append(
        f"**Headline:** `{best_label}` scored {_pct(best['top1'])} vs {_pct(deep_row['top1'])} for the deep Stockfish top move "
        f"({gain:+.2f} percentage points; {best['vs_deep_wins']} positions won, {best['vs_deep_losses']} lost; "
        f"exact McNemar p {_pval(p)})."
    )
    lines.append("")
    if significant:
        reading = (
            "Allie still beats the deeper engine baseline by a statistically significant margin on this sample. "
            "Together with the full-test-set result, this supports moving toward a maintainer proposal and "
            "architecture discussion."
        )
    else:
        reading = (
            "Allie's advantage over the deeper engine baseline is not statistically significant on this sample. "
            "The earlier +10 pp result was measured against a weaker (60k-node) engine baseline, so the feature "
            "case is weaker than the first comparison suggested."
        )
    lines.append(f"**Reading:** {reading}")
    lines.append("")
    dvs = results["deep_vs_shallow"]
    lines.append(
        f"Deep and shallow Stockfish disagreed on **{dvs['disagreements']}** of {n} sample positions; among disagreements, "
        f"deep was right {dvs['wins']} times and shallow {dvs['losses']} times. Overall the deeper search changed "
        f"top-1 accuracy by {dvs['gain_pp']:+.2f} pp on the sample."
    )
    lines.append("")

    for key, title, first_col in (
        ("by_engine_gap", "Sample accuracy by shallow-engine gap (rank 1 vs rank 2)", "shallow gap"),
        ("by_event", "Sample accuracy by unseen event", "event"),
    ):
        lines.append(f"### {title}")
        lines.append("")
        table_rows = []
        for row in results["breakdowns"][key]:
            cells = [row["bucket"], row["n"]] + [_pct(row[p]) for p in ["shallow_60k", "deep_5m"] + [r["predictor"] for r in results["models"] if r["predictor"] not in {"shallow_60k", "deep_5m"}]]
            table_rows.append(cells)
        headers = [first_col, "positions", "Stockfish 60k", "Stockfish deep"] + [
            r["predictor"] for r in results["models"] if r["predictor"] not in {"shallow_60k", "deep_5m"}
        ]
        lines.append(_markdown_table(headers, table_rows))
        lines.append("")

    lines.append("## Caveats")
    lines.append("")
    for caveat in results["caveats"]:
        lines.append(f"- {caveat}")
    lines.append("")
    lines.append("## Next steps")
    lines.append("")
    if significant:
        lines.append(
            "- If this holds on a larger sample (or the full 7,896 positions at a deeper budget), write the maintainer "
            "proposal and board mockup with the full-test Allie numbers and the deep-baseline sanity check."
        )
        lines.append(
            "- Engineering budget to present: Allie 2.3 int8 weights (2.3 GB), ~37 ms median per position on 8 CPU "
            "threads and ~12 s model load with cached weights in our Docker test; Lichess hosting/architecture "
            "still to be agreed."
        )
    else:
        lines.append("- Increase the deep-baseline sample before concluding; 300 positions is small for a modest gap.")
        lines.append("- If the gap stays non-significant, do not pitch the feature as a second arrow yet.")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Run deep Stockfish on the deterministic sample")
    run_p.add_argument("--engine-tag", default=DEFAULT_SHALLOW_TAG)
    run_p.add_argument("--per-event", type=int, default=100)
    run_p.add_argument("--seed", type=int, default=42)
    run_p.add_argument("--nodes", type=int, default=5_000_000)
    run_p.add_argument("--threads", type=int, default=12)
    run_p.add_argument("--hash-mb", type=int, default=512)
    run_p.add_argument("--tag", default=DEFAULT_DEEP_TAG)
    run_p.add_argument("--stockfish", type=Path, default=DEFAULT_STOCKFISH)
    run_p.add_argument("--force", action="store_true")

    rep_p = sub.add_parser("report", help="Compare Allie and deep Stockfish and write the report")
    rep_p.add_argument("--shallow-tag", default=DEFAULT_SHALLOW_TAG)
    rep_p.add_argument("--deep-tag", default=DEFAULT_DEEP_TAG)
    rep_p.add_argument("--prediction", action="append", type=Path, default=None)
    rep_p.add_argument("--report", type=Path, default=None)
    rep_p.add_argument("--results", type=Path, default=None)

    args = parser.parse_args()
    if args.command == "run":
        run_deep(
            engine_tag=args.engine_tag,
            per_event=args.per_event,
            seed=args.seed,
            nodes=args.nodes,
            threads=args.threads,
            hash_mb=args.hash_mb,
            tag=args.tag,
            stockfish=args.stockfish,
            force=args.force,
        )
    else:
        paths = args.prediction or _allie_files()
        results = build_report(
            shallow_tag=args.shallow_tag,
            deep_tag=args.deep_tag,
            prediction_paths=paths,
            report_path=args.report,
            results_path=args.results,
        )
        print(json.dumps({r["predictor"]: round(100 * r["top1"], 2) for r in results["models"]}, indent=2))
        print("best Allie:", results["best_allie"], "vs deep:", results["best_vs_deep"])
        print("report:", args.report or (REPORTS_DIR / "DEEP_ENGINE_RESULTS.md"))


if __name__ == "__main__":
    main()
