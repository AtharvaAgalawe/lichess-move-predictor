"""Evaluate Allie on the held-out broadcast positions from the first experiment.

This module runs inside Allie's own Linux environment (see scripts/allie/Dockerfile);
our project's main environment does not install torch/Allie. It only depends on
the standard library plus `chess` and `allie`, both present in Allie's venv.

Input:  data/engine/<engine-tag>.jsonl  (positions selected by our Stockfish step)
        data/processed/moves/*.jsonl    (move histories and clocks)
Output: data/processed/allie/<tag>.jsonl  (one prediction per position, resumable)

For each position, Allie receives:
  - all moves before the position (UCI),
  - the post-move `[%clk]` clocks of those moves (as in PGN),
  - both players' FIDE ratings from the broadcast,
  - the event time control (base+increment in seconds),
and returns its full move-probability distribution for the side to move. No
information from the current or future move is passed.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import statistics
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MOVES_DIR = PROJECT_ROOT / "data" / "processed" / "moves"
ENGINE_DIR = PROJECT_ROOT / "data" / "engine"
ALLIE_OUT_DIR = PROJECT_ROOT / "data" / "processed" / "allie"


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_games() -> dict[tuple[str, str], list[dict[str, Any]]]:
    games: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for path in sorted(MOVES_DIR.glob("*.jsonl")):
        for row in read_jsonl(path):
            games[(row["event_id"], row["game_id"])].append(row)
    for rows in games.values():
        rows.sort(key=lambda r: r["ply"])
    return games


def select_positions(
    engine_path: Path,
    games: dict[tuple[str, str], list[dict[str, Any]]],
    *,
    split: str,
    min_rating: int,
    min_ply: int,
) -> list[tuple[dict[str, Any], list[dict[str, Any]]]]:
    """Return (current move row, prior rows in that game) for each eligible engine position."""
    by_key: dict[str, dict[str, Any]] = {}
    for rows in games.values():
        for row in rows:
            by_key[f"{row['event_id']}|{row['game_id']}|{row['ply']}"] = row

    selected: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []
    for engine_row in read_jsonl(engine_path):
        move_row = by_key.get(engine_row["key"])
        if move_row is None:
            continue
        if move_row["split"] != split or not move_row.get("clock_valid"):
            continue
        if move_row["ply"] < min_ply:
            continue
        if (move_row.get("mover_elo") or 0) < min_rating or (move_row.get("opponent_elo") or 0) < min_rating:
            continue
        prior = [row for row in games[(move_row["event_id"], move_row["game_id"])] if row["ply"] < move_row["ply"]]
        if len(prior) != move_row["ply"] - 1:
            raise ValueError(f"Non-contiguous history for {engine_row['key']}: {len(prior)} prior rows")
        selected.append((move_row, prior))

    selected.sort(key=lambda item: (item[0]["event_id"], item[0]["game_id"], item[0]["ply"]))
    return selected


def run(
    *,
    model: str,
    engine_tag: str,
    split: str,
    min_rating: int,
    min_ply: int,
    threads: int,
    backend: str,
    limit: int | None,
    force: bool,
    tag: str | None,
) -> Path:
    engine_path = ENGINE_DIR / f"{engine_tag}.jsonl"
    if not engine_path.exists():
        raise FileNotFoundError(f"{engine_path} not found; run our Stockfish analysis first")

    games = load_games()
    positions = select_positions(engine_path, games, split=split, min_rating=min_rating, min_ply=min_ply)
    if limit:
        positions = positions[:limit]
    if not positions:
        raise RuntimeError("No positions selected")

    ALLIE_OUT_DIR.mkdir(parents=True, exist_ok=True)
    tag = tag or f"{model.rsplit('/', 1)[-1]}_{split}"
    out_path = ALLIE_OUT_DIR / f"{tag}.jsonl"
    meta_path = ALLIE_OUT_DIR / f"{tag}.meta.json"
    if force and out_path.exists():
        out_path.unlink()
    done_keys: set[str] = set()
    if out_path.exists():
        for row in read_jsonl(out_path):
            if row.get("key") and "error" not in row:
                done_keys.add(row["key"])
    todo = [(move_row, prior) for move_row, prior in positions if move_row_key(move_row) not in done_keys]
    print(f"{len(positions)} {split} positions selected; {len(done_keys)} done, {len(todo)} to run", flush=True)

    if todo:
        # Imported lazily so --help works without Allie installed.
        from allie.lichess.api import Allie

        started = time.perf_counter()
        allie = Allie.from_pretrained(model, threads=threads, backend=backend)
        load_s = time.perf_counter() - started
        print(f"Loaded Allie ({model}, backend={backend}, threads={threads}) in {load_s:.1f}s", flush=True)

        latencies: list[float] = []
        errors = 0
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("a", encoding="utf-8") as out:
            run_start = time.perf_counter()
            for index, (move_row, prior) in enumerate(todo, start=1):
                key = move_row_key(move_row)
                moves = [row["uci"] for row in prior]
                clocks = [row.get("post_clock_s") for row in prior]
                time_control = f"{int(move_row['base_s'])}+{int(move_row['increment_s'])}"
                t0 = time.perf_counter()
                try:
                    probs: dict[str, float] = allie.predict(
                        moves,
                        white_elo=int(move_row["white_elo"]),
                        black_elo=int(move_row["black_elo"]),
                        time_control=time_control,
                        clocks=clocks,
                    )
                except Exception as exc:  # keep the batch going; report counts errors
                    errors += 1
                    out.write(
                        json.dumps(
                            {
                                "key": key,
                                "event_id": move_row["event_id"],
                                "split": move_row["split"],
                                "error": f"{type(exc).__name__}: {exc}",
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    out.flush()
                    print(f"  error on {key}: {type(exc).__name__}: {exc}", flush=True)
                    continue
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                latencies.append(elapsed_ms)
                actual = move_row["uci"]
                ranked = list(probs.items())
                actual_rank = next((i + 1 for i, (uci, _p) in enumerate(ranked) if uci == actual), None)
                row_out = {
                    "key": key,
                    "event_id": move_row["event_id"],
                    "event_name": move_row["event_name"],
                    "split": move_row["split"],
                    "fide_tc": move_row["fide_tc"],
                    "game_id": move_row["game_id"],
                    "ply": move_row["ply"],
                    "actual_uci": actual,
                    "top_uci": ranked[0][0],
                    "top_p": round(float(ranked[0][1]), 8),
                    "top_moves": [[uci, round(float(p), 8)] for uci, p in ranked[:8]],
                    "actual_p": round(float(probs.get(actual, 0.0)), 8),
                    "actual_rank": actual_rank,
                    "n_legal": len(ranked),
                    "elapsed_ms": round(elapsed_ms, 3),
                    "model": model,
                    "white_elo": int(move_row["white_elo"]),
                    "black_elo": int(move_row["black_elo"]),
                    "start_clock_s": move_row["start_clock_s"],
                    "time_control": time_control,
                }
                out.write(json.dumps(row_out, ensure_ascii=False) + "\n")
                out.flush()
                if index % 250 == 0 or index == len(todo):
                    elapsed_s = time.perf_counter() - run_start
                    rate = index / elapsed_s if elapsed_s > 0 else 0.0
                    print(
                        f"  {index}/{len(todo)} ({rate:.1f} pos/s; "
                        f"median {statistics.median(latencies[-250:]):.1f} ms/pos; errors {errors})",
                        flush=True,
                    )
        meta = {
            "model": model,
            "allie_version": _package_version("allie"),
            "backend": backend,
            "threads": threads,
            "search": 0,
            "engine_tag": engine_tag,
            "split": split,
            "min_rating": min_rating,
            "min_ply": min_ply,
            "selected_positions": len(positions),
            "ran_this_invocation": len(todo),
            "load_seconds": round(load_s, 2),
            "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    else:
        print("Nothing to do; all selected positions are already cached.", flush=True)

    summarize_output(out_path)
    return out_path


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def move_row_key(row: dict[str, Any]) -> str:
    return f"{row['event_id']}|{row['game_id']}|{row['ply']}"


def summarize_output(path: Path) -> None:
    rows = [row for row in read_jsonl(path) if "error" not in row]
    errors = sum(1 for row in read_jsonl(path) if "error" in row)
    if not rows:
        print(f"{path}: no successful predictions ({errors} errors)")
        return
    correct = sum(row["top_uci"] == row["actual_uci"] for row in rows)
    latencies = sorted(row["elapsed_ms"] for row in rows)
    p95 = latencies[min(len(latencies) - 1, int(0.95 * len(latencies)))]
    by_model = sorted({row["model"] for row in rows})
    print(
        f"{path}: {len(rows)} predictions ({errors} errors); models={by_model}; "
        f"top-1={100 * correct / len(rows):.2f}%; "
        f"latency mean={statistics.mean(latencies):.1f} ms, median={statistics.median(latencies):.1f} ms, p95={p95:.1f} ms"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="yimingzhang/allie-2.3", help="Hugging Face repo or local model directory")
    parser.add_argument("--engine-tag", default="sf19_mpv8_n60k")
    parser.add_argument("--split", default="test")
    parser.add_argument("--min-rating", type=int, default=2400)
    parser.add_argument("--min-ply", type=int, default=8)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--backend", choices=["rust", "torch"], default="rust")
    parser.add_argument("--tag", default=None, help="Output name under data/processed/allie/")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    run(
        model=args.model,
        engine_tag=args.engine_tag,
        split=args.split,
        min_rating=args.min_rating,
        min_ply=args.min_ply,
        threads=args.threads,
        backend=args.backend,
        limit=args.limit,
        force=args.force,
        tag=args.tag,
    )


if __name__ == "__main__":
    main()
