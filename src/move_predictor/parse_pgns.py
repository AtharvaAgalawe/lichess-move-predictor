"""Parse cached broadcast PGNs into one JSONL row per half-move."""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
from typing import Any, Iterator

import chess
import chess.pgn
import pandas as pd

from .clocks import start_clock_for_move
from .config import PROCESSED_DIR, EventConfig, load_events


def _int_or_none(value: str | None) -> int | None:
    if value is None:
        return None
    value = value.strip()
    return int(value) if value.isdigit() else None


def _game_url_id(game: chess.pgn.Game) -> str:
    game_url = game.headers.get("GameURL") or ""
    if game_url:
        return game_url.rstrip("/").rsplit("/", 1)[-1]
    site = game.headers.get("Site") or ""
    return site.rstrip("/").rsplit("/", 1)[-1]


def iter_games_from_pgn_dir(pgn_dir: Path) -> Iterator[chess.pgn.Game]:
    for pgn_path in sorted(pgn_dir.glob("*.pgn")):
        text = pgn_path.read_text(encoding="utf-8-sig")
        stream = io.StringIO(text)
        while True:
            game = chess.pgn.read_game(stream)
            if game is None:
                break
            if game.errors:
                # Keep going: one malformed game should not discard a whole round.
                print(f"  warning: PGN errors in {pgn_path.name}: {game.errors[:2]}")
            yield game


def parse_event(event: EventConfig) -> list[dict[str, Any]]:
    rounds_dir = event.raw_dir / "rounds"
    if not rounds_dir.exists():
        raise FileNotFoundError(f"{rounds_dir} not found; run fetch_events first")

    rows: list[dict[str, Any]] = []
    skipped_games: dict[str, int] = {}

    def skip(reason: str) -> None:
        skipped_games[reason] = skipped_games.get(reason, 0) + 1

    for game in iter_games_from_pgn_dir(rounds_dir):
        headers = game.headers
        variant = headers.get("Variant", "Standard")
        if variant != "Standard":
            skip("non_standard_variant")
            continue

        round_id = _round_id_for_game(game, rounds_dir)
        white_elo = _int_or_none(headers.get("WhiteElo"))
        black_elo = _int_or_none(headers.get("BlackElo"))
        base_row: dict[str, Any] = {
            "event_id": event.id,
            "event_name": event.name,
            "event_tier": event.tier,
            "fide_tc": event.fide_tc,
            "split": event.split,
            "round_id": round_id,
            "game_id": _game_url_id(game),
            "white": headers.get("White"),
            "black": headers.get("Black"),
            "white_elo": white_elo,
            "black_elo": black_elo,
            "white_title": headers.get("WhiteTitle"),
            "black_title": headers.get("BlackTitle"),
            "white_fide_id": headers.get("WhiteFideId"),
            "black_fide_id": headers.get("BlackFideId"),
            "date": headers.get("UTCDate") or headers.get("Date"),
            "result": headers.get("Result"),
            "pgn_time_control": headers.get("TimeControl"),
            "base_s": event.base_s,
            "increment_s": event.increment_s,
        }

        last_post_clock: dict[chess.Color, float | None] = {chess.WHITE: None, chess.BLACK: None}
        board = game.board()
        for ply, node in enumerate(game.mainline(), start=1):
            move = node.move
            if move is None or not board.is_legal(move):
                skip("illegal_or_missing_move")
                break
            mover_color = board.turn
            mover = "white" if mover_color == chess.WHITE else "black"
            mover_elo = white_elo if mover_color == chess.WHITE else black_elo
            opponent_elo = black_elo if mover_color == chess.WHITE else white_elo

            post_s = node.clock()
            clock = start_clock_for_move(
                last_post_clock[mover_color],
                post_s,
                base_s=event.base_s,
                increment_s=event.increment_s,
            )
            if post_s is not None:
                last_post_clock[mover_color] = post_s

            rows.append(
                {
                    **base_row,
                    "ply": ply,
                    "move_number": (ply + 1) // 2,
                    "side": mover,
                    "mover_elo": mover_elo,
                    "opponent_elo": opponent_elo,
                    "mover_title": headers.get("WhiteTitle" if mover == "white" else "BlackTitle"),
                    "mover_fide_id": headers.get("WhiteFideId" if mover == "white" else "BlackFideId"),
                    "fen_before": board.fen(),
                    "uci": move.uci(),
                    "san": board.san(move),
                    "start_clock_s": clock.start_s,
                    "post_clock_s": clock.post_s,
                    "think_time_s": clock.think_s,
                    "clock_valid": clock.valid,
                    "clock_reason": clock.reason,
                }
            )
            board.push(move)

        if len(list(game.mainline())) == 0:
            skip("empty_game")

    if skipped_games:
        print(f"[{event.id}] skipped games: {skipped_games}")
    return rows


def _round_id_for_game(game: chess.pgn.Game, rounds_dir: Path) -> str:
    broadcast_url = game.headers.get("BroadcastURL") or ""
    candidate = broadcast_url.rstrip("/").rsplit("/", 1)[-1]
    if (rounds_dir / f"{candidate}.pgn").exists():
        return candidate
    for pgn_path in rounds_dir.glob("*.pgn"):
        if f"/{pgn_path.stem}" in broadcast_url or f"/{pgn_path.stem}/" in (game.headers.get("GameURL") or ""):
            return pgn_path.stem
    return candidate or "unknown"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--event", action="append", help="Only parse this event id (repeatable)")
    args = parser.parse_args()

    events = load_events()
    if args.event:
        events = [event for event in events if event.id in set(args.event)]
        if not events:
            raise SystemExit("No configured event matched --event")

    out_dir = PROCESSED_DIR / "moves"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: list[dict[str, Any]] = []
    for event in events:
        rows = parse_event(event)
        out_path = out_dir / f"{event.id}.jsonl"
        with out_path.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        df = pd.DataFrame(rows)
        if df.empty:
            print(f"[{event.id}] no moves parsed")
            continue
        valid = df[df["clock_valid"]]
        top = df[(df["mover_elo"].fillna(0) >= 2400) & (df["opponent_elo"].fillna(0) >= 2400)]
        item = {
            "event_id": event.id,
            "name": event.name,
            "split": event.split,
            "fide_tc": event.fide_tc,
            "games": int(df["game_id"].nunique()),
            "moves": len(df),
            "moves_clock_valid_pct": round(100 * df["clock_valid"].mean(), 1),
            "top_moves": len(top),
            "top_moves_clock_valid_pct": round(100 * top["clock_valid"].mean(), 1) if len(top) else 0.0,
            "invalid_reasons": df.loc[~df["clock_valid"], "clock_reason"].value_counts().to_dict(),
        }
        summary.append(item)
        print(
            f"[{event.id}] {item['split']}/{item['fide_tc']}: {item['games']} games, "
            f"{item['moves']} moves ({item['moves_clock_valid_pct']}% valid clocks); "
            f"both>=2400: {item['top_moves']} moves ({item['top_moves_clock_valid_pct']}% valid)"
        )

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    (PROCESSED_DIR / "parse_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
