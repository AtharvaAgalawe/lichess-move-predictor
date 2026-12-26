"""Run Stockfish MultiPV over sampled top-level broadcast positions.

The output is one JSON object per position, cached under data/engine/, so the
run can be interrupted and resumed. Engine settings are encoded in the output
file name; changing them starts a separate cache.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import chess
import chess.engine
from tqdm import tqdm

from .config import ENGINE_DIR, PROCESSED_DIR, TOOLS_DIR, EventConfig, load_events

DEFAULT_STOCKFISH = TOOLS_DIR / "stockfish" / ("stockfish.exe" if __import__("os").name == "nt" else "stockfish")


def default_tag(multipv: int, nodes: int) -> str:
    return f"mpv{multipv}_nodes{nodes}"


def _read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


class EngineCache:
    def __init__(self, path: Path):
        self.path = path
        self.keys: set[str] = set()
        if path.exists():
            for row in _read_jsonl(path):
                self.keys.add(row["key"])
        self._file = path.open("a", encoding="utf-8")

    def add(self, row: dict[str, Any]) -> None:
        self._file.write(json.dumps(row, ensure_ascii=False) + "\n")
        self._file.flush()
        self.keys.add(row["key"])

    def close(self) -> None:
        self._file.close()


def select_positions(
    events: list[EventConfig],
    *,
    min_rating: int,
    min_ply: int,
    every: int,
    max_per_game: int,
) -> list[dict[str, Any]]:
    """Load parsed moves and apply deterministic sampling."""
    selected: list[dict[str, Any]] = []
    for event in events:
        path = PROCESSED_DIR / "moves" / f"{event.id}.jsonl"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found; run parse_pgns first")
        per_game: dict[str, list[dict[str, Any]]] = {}
        for row in _read_jsonl(path):
            if not row.get("clock_valid"):
                continue
            if (row.get("mover_elo") or 0) < min_rating or (row.get("opponent_elo") or 0) < min_rating:
                continue
            if row["ply"] < min_ply:
                continue
            per_game.setdefault(row["game_id"], []).append(row)
        for rows in per_game.values():
            rows.sort(key=lambda r: r["ply"])
            rows = [row for i, row in enumerate(rows) if i % every == 0]
            if max_per_game > 0:
                rows = rows[:max_per_game]
            selected.extend(rows)
    selected.sort(key=lambda r: (r["split"], r["event_id"], r["game_id"], r["ply"]))
    return selected


def _analyse_one(
    engine: chess.engine.SimpleEngine,
    board: chess.Board,
    *,
    multipv: int,
    nodes: int,
) -> list[dict[str, Any]]:
    infos = engine.analyse(board, chess.engine.Limit(nodes=nodes), multipv=multipv)
    candidates: list[dict[str, Any]] = []
    for info in infos:
        pv = info.get("pv") or []
        if not pv:
            continue
        score = info["score"].pov(board.turn)
        candidates.append(
            {
                "uci": pv[0].uci(),
                "rank": int(info.get("multipv", len(candidates) + 1)),
                "score_cp": int(score.score(mate_score=10000)),
                "mate": score.mate(),
            }
        )
    candidates.sort(key=lambda c: c["rank"])
    return candidates


def analyse(
    *,
    events: list[EventConfig],
    multipv: int,
    nodes: int,
    threads: int,
    hash_mb: int,
    min_rating: int,
    min_ply: int,
    every: int,
    max_per_game: int,
    limit: int | None,
    tag: str | None,
    stockfish: Path,
) -> Path:
    if not stockfish.exists():
        raise FileNotFoundError(f"Stockfish not found at {stockfish}; run download_stockfish first")
    positions = select_positions(
        events, min_rating=min_rating, min_ply=min_ply, every=every, max_per_game=max_per_game
    )
    if limit:
        positions = positions[:limit]
    print(
        f"{len(positions)} positions selected "
        f"(train={sum(p['split'] == 'train' for p in positions)}, test={sum(p['split'] == 'test' for p in positions)})"
    )

    ENGINE_DIR.mkdir(parents=True, exist_ok=True)
    tag = tag or default_tag(multipv, nodes)
    out_path = ENGINE_DIR / f"{tag}.jsonl"
    cache = EngineCache(out_path)
    todo = [p for p in positions if f"{p['event_id']}|{p['game_id']}|{p['ply']}" not in cache.keys]
    print(f"cache {out_path.name}: {len(positions) - len(todo)} done, {len(todo)} to analyse")

    if not todo:
        cache.close()
        return out_path

    times_ms: list[float] = []
    rank_counter: Counter[int] = Counter()
    uncovered = 0
    engine = chess.engine.SimpleEngine.popen_uci(str(stockfish))
    try:
        engine.configure({"Threads": threads, "Hash": hash_mb})
        with tqdm(total=len(todo), unit="pos") as progress:
            for row in todo:
                board = chess.Board(row["fen_before"])
                started = time.perf_counter()
                candidates = _analyse_one(engine, board, multipv=multipv, nodes=nodes)
                elapsed_ms = (time.perf_counter() - started) * 1000
                times_ms.append(elapsed_ms)

                actual = row["uci"]
                actual_rank = next((c["rank"] for c in candidates if c["uci"] == actual), None)
                if actual_rank is None:
                    uncovered += 1
                else:
                    rank_counter[actual_rank] += 1

                cache.add(
                    {
                        "key": f"{row['event_id']}|{row['game_id']}|{row['ply']}",
                        "event_id": row["event_id"],
                        "game_id": row["game_id"],
                        "ply": row["ply"],
                        "fen": row["fen_before"],
                        "actual_uci": actual,
                        "candidates": candidates,
                        "elapsed_ms": round(elapsed_ms, 2),
                    }
                )
                progress.update(1)
    finally:
        engine.quit()
        cache.close()

    total = len(times_ms) + (len(positions) - len(todo))
    if times_ms:
        print(
            f"analysed {len(times_ms)} positions in {sum(times_ms) / 1000:.1f}s; "
            f"mean {statistics.mean(times_ms):.0f} ms, median {statistics.median(times_ms):.0f} ms per position"
        )
        covered = len(times_ms) - uncovered
        print(
            f"this run: actual move in top {multipv}: {covered}/{len(times_ms)} "
            f"({100 * covered / len(times_ms):.1f}%); rank counts: {dict(sorted(rank_counter.items()))}"
        )
    print(f"total positions with cached engine candidates: {total}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--event", action="append", help="Only analyse this event id (repeatable)")
    parser.add_argument("--multipv", type=int, default=8)
    parser.add_argument("--nodes", type=int, default=30000)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--hash-mb", type=int, default=256)
    parser.add_argument("--min-rating", type=int, default=2400)
    parser.add_argument("--min-ply", type=int, default=8)
    parser.add_argument("--every", type=int, default=1, help="Keep every Nth eligible move per game")
    parser.add_argument("--max-per-game", type=int, default=0, help="0 = no cap")
    parser.add_argument("--limit", type=int, default=None, help="Analyse at most N uncached positions")
    parser.add_argument("--tag", default=None, help="Cache name under data/engine/ (default: mpvX_nodesY)")
    parser.add_argument("--stockfish", type=Path, default=DEFAULT_STOCKFISH)
    args = parser.parse_args()

    events = load_events()
    if args.event:
        events = [event for event in events if event.id in set(args.event)]
        if not events:
            raise SystemExit("No configured event matched --event")
    analyse(
        events=events,
        multipv=args.multipv,
        nodes=args.nodes,
        threads=args.threads,
        hash_mb=args.hash_mb,
        min_rating=args.min_rating,
        min_ply=args.min_ply,
        every=args.every,
        max_per_game=args.max_per_game,
        limit=args.limit,
        tag=args.tag,
        stockfish=args.stockfish,
    )


if __name__ == "__main__":
    main()
