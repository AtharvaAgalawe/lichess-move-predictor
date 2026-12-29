"""Join parsed moves with Stockfish candidates and build reranker features."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import chess
import numpy as np
import pandas as pd

from .config import ENGINE_DIR, PROCESSED_DIR, EventConfig

PIECE_VALUES = {
    chess.PAWN: 1.0,
    chess.KNIGHT: 3.0,
    chess.BISHOP: 3.0,
    chess.ROOK: 5.0,
    chess.QUEEN: 9.0,
    chess.KING: 0.0,
}

ENGINE_ONLY_FEATURES = [
    "rank",
    "score_cp",
    "score_gap",
    "score_gap_log",
    "is_best",
    "is_mate",
    "piece_pawn",
    "piece_knight",
    "piece_bishop",
    "piece_rook",
    "piece_queen",
    "piece_king",
    "is_capture",
    "is_check",
    "is_castle",
    "is_promotion",
    "is_en_passant",
    "is_pawn_push",
    "captured_value",
    "to_center",
    "ply",
    "non_pawn_material",
]

RATING_CLOCK_FEATURES = [
    "mover_elo",
    "opponent_elo",
    "elo_diff",
    "clock_log10",
    "clock_ratio",
    "increment_s",
    "tc_standard",
    "tc_rapid",
    "tc_blitz",
]

# Candidate-independent features only change a linear model's ranking through
# interactions. Trees can learn these interactions themselves.
_FLAG_INTERACTIONS = [
    ("is_capture", "capture"),
    ("is_check", "check"),
    ("is_castle", "castle"),
    ("is_pawn_push", "pawn_push"),
    ("piece_queen", "queen"),
    ("piece_king", "king"),
]

INTERACTION_FEATURES = [
    "gap_over_100",
    "elo_centered",
    "clock_centered",
    "gap_x_elo",
    "gap_x_clock",
    "rank_x_elo",
    "rank_x_clock",
] + [
    name
    for flag_col, short in _FLAG_INTERACTIONS
    for name in (f"{flag_col}_x_clock", f"{flag_col}_x_elo")
]

# Features that vary between candidates of the same position. Constant
# position-level features (ply, material, time control, main effects of rating
# and clock) cancel out in a conditional-logit softmax.
CONDITIONAL_FEATURES = [
    col for col in ENGINE_ONLY_FEATURES if col not in {"ply", "non_pawn_material"}
] + [
    "gap_over_100",
    "gap_x_elo",
    "gap_x_clock",
    "rank_x_elo",
    "rank_x_clock",
] + [
    name
    for flag_col, short in _FLAG_INTERACTIONS
    for name in (f"{flag_col}_x_clock", f"{flag_col}_x_elo")
]


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def move_key(event_id: str, game_id: str, ply: int) -> str:
    return f"{event_id}|{game_id}|{ply}"


def load_moves(events: list[EventConfig]) -> dict[str, dict[str, Any]]:
    moves: dict[str, dict[str, Any]] = {}
    for event in events:
        path = PROCESSED_DIR / "moves" / f"{event.id}.jsonl"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found; run parse_pgns first")
        for row in read_jsonl(path):
            moves[move_key(row["event_id"], row["game_id"], row["ply"])] = row
    return moves


def _non_pawn_material(board: chess.Board) -> float:
    total = 0.0
    for piece_type in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN):
        total += len(board.pieces(piece_type, chess.WHITE)) * PIECE_VALUES[piece_type]
        total += len(board.pieces(piece_type, chess.BLACK)) * PIECE_VALUES[piece_type]
    return total


def _candidate_features(
    board: chess.Board,
    move: chess.Move,
    candidate: dict[str, Any],
    *,
    best_cp: int,
) -> dict[str, float]:
    piece = board.piece_at(move.from_square)
    piece_type = piece.piece_type if piece else chess.PAWN
    captured = board.piece_at(move.to_square)
    if captured is None and board.is_en_passant(move):
        captured_value = 1.0
    else:
        captured_value = PIECE_VALUES[captured.piece_type] if captured else 0.0

    after = board.copy(stack=False)
    after.push(move)

    to_file = chess.square_file(move.to_square)
    to_rank = chess.square_rank(move.to_square)
    score_cp = float(np.clip(candidate["score_cp"], -1500, 1500))
    gap = float(np.clip(max(0.0, best_cp - candidate["score_cp"]), 0, 3000))

    return {
        "rank": float(candidate["rank"]),
        "score_cp": score_cp,
        "score_gap": gap,
        "score_gap_log": float(np.log1p(gap)),
        "is_best": 1.0 if candidate["rank"] == 1 else 0.0,
        "is_mate": 1.0 if candidate.get("mate") is not None else 0.0,
        "piece_pawn": 1.0 if piece_type == chess.PAWN else 0.0,
        "piece_knight": 1.0 if piece_type == chess.KNIGHT else 0.0,
        "piece_bishop": 1.0 if piece_type == chess.BISHOP else 0.0,
        "piece_rook": 1.0 if piece_type == chess.ROOK else 0.0,
        "piece_queen": 1.0 if piece_type == chess.QUEEN else 0.0,
        "piece_king": 1.0 if piece_type == chess.KING else 0.0,
        "is_capture": 1.0 if board.is_capture(move) else 0.0,
        "is_check": 1.0 if after.is_check() else 0.0,
        "is_castle": 1.0 if board.is_castling(move) else 0.0,
        "is_promotion": 1.0 if move.promotion is not None else 0.0,
        "is_en_passant": 1.0 if board.is_en_passant(move) else 0.0,
        "is_pawn_push": 1.0 if piece_type == chess.PAWN and not board.is_capture(move) else 0.0,
        "captured_value": captured_value,
        "to_center": 1.0 if (2 <= to_file <= 5 and 2 <= to_rank <= 5) else 0.0,
    }


def build_frames(
    moves: dict[str, dict[str, Any]],
    engine_path: Path,
    *,
    min_rating: int,
    min_ply: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (positions, candidate_rows).

    `positions` has one row per engine-analysed position (including positions
    whose actual move fell outside the candidate set). `candidate_rows` has K
    rows per covered position and is what models train on.
    """
    position_rows: list[dict[str, Any]] = []
    candidate_rows: list[dict[str, Any]] = []

    for engine_row in read_jsonl(engine_path):
        key = engine_row["key"]
        move_row = moves.get(key)
        if move_row is None:
            continue
        if not move_row.get("clock_valid"):
            continue
        if move_row["ply"] < min_ply:
            continue
        if (move_row.get("mover_elo") or 0) < min_rating or (move_row.get("opponent_elo") or 0) < min_rating:
            continue

        board = chess.Board(engine_row["fen"])
        candidates = engine_row.get("candidates") or []
        if not candidates:
            continue
        actual_uci = engine_row["actual_uci"]
        covered = any(c["uci"] == actual_uci for c in candidates)
        rank1_uci = next((c["uci"] for c in candidates if c["rank"] == 1), None)

        ranked_candidates = sorted(candidates, key=lambda c: c["rank"])
        # MultiPV lines at a fixed node budget can very occasionally report a slightly
        # higher score for rank 2 than rank 1; clamp the gap at zero for bucketing.
        top_gap_cp = (
            float(max(0.0, ranked_candidates[0]["score_cp"] - ranked_candidates[1]["score_cp"]))
            if len(ranked_candidates) >= 2
            else float("nan")
        )

        start_clock_s = float(move_row["start_clock_s"])
        mover_elo = float(move_row["mover_elo"])
        opponent_elo = float(move_row["opponent_elo"])
        base_s = float(move_row["base_s"])
        increment_s = float(move_row["increment_s"])
        fide_tc = move_row["fide_tc"]
        clock_log10 = float(np.log10(max(start_clock_s, 0.0) + 1.0))

        position_rows.append(
            {
                "key": key,
                "event_id": move_row["event_id"],
                "event_name": move_row["event_name"],
                "event_tier": move_row["event_tier"],
                "split": move_row["split"],
                "fide_tc": fide_tc,
                "round_id": move_row["round_id"],
                "game_id": move_row["game_id"],
                "white": move_row["white"],
                "black": move_row["black"],
                "mover": move_row["side"],
                "mover_elo": mover_elo,
                "opponent_elo": opponent_elo,
                "ply": int(move_row["ply"]),
                "start_clock_s": start_clock_s,
                "increment_s": increment_s,
                "base_s": base_s,
                "clock_ratio": start_clock_s / base_s if base_s else float("nan"),
                "clock_log10": clock_log10,
                "actual_uci": actual_uci,
                "actual_san": move_row["san"],
                "covered": bool(covered),
                "engine_top_correct": rank1_uci == actual_uci,
                "top_gap_cp": top_gap_cp,
                "engine_candidate_count": len(candidates),
                "engine_mean_ms": float(engine_row.get("elapsed_ms") or 0.0),
            }
        )

        if not covered:
            continue

        best_cp = max(c["score_cp"] for c in candidates)
        non_pawn_material = _non_pawn_material(board)
        for candidate in candidates:
            move = chess.Move.from_uci(candidate["uci"])
            row: dict[str, Any] = {
                "key": key,
                "event_id": move_row["event_id"],
                "split": move_row["split"],
                "fide_tc": fide_tc,
                "game_id": move_row["game_id"],
                "ply": int(move_row["ply"]),
                "candidate_uci": candidate["uci"],
                "candidate_san": board.san(move),
                "candidate_rank": int(candidate["rank"]),
                "is_actual": candidate["uci"] == actual_uci,
                "mover_elo": mover_elo,
                "opponent_elo": opponent_elo,
                "elo_diff": mover_elo - opponent_elo,
                "start_clock_s": start_clock_s,
                "increment_s": increment_s,
                "clock_log10": clock_log10,
                "clock_ratio": start_clock_s / base_s if base_s else float("nan"),
                "non_pawn_material": non_pawn_material,
                "tc_standard": 1.0 if fide_tc == "standard" else 0.0,
                "tc_rapid": 1.0 if fide_tc == "rapid" else 0.0,
                "tc_blitz": 1.0 if fide_tc == "blitz" else 0.0,
            }
            row.update(_candidate_features(board, move, candidate, best_cp=best_cp))

            # Interaction terms for linear models, plus the centered main effects.
            gap_over_100 = row["score_gap"] / 100.0
            elo_centered = (mover_elo - 2600.0) / 100.0
            clock_centered = clock_log10 - 2.5
            row.update(
                {
                    "gap_over_100": gap_over_100,
                    "elo_centered": elo_centered,
                    "clock_centered": clock_centered,
                    "gap_x_elo": gap_over_100 * elo_centered,
                    "gap_x_clock": gap_over_100 * clock_centered,
                    "rank_x_elo": row["rank"] * elo_centered,
                    "rank_x_clock": row["rank"] * clock_centered,
                }
            )
            for flag_col, _short in _FLAG_INTERACTIONS:
                row[f"{flag_col}_x_clock"] = row[flag_col] * clock_centered
                row[f"{flag_col}_x_elo"] = row[flag_col] * elo_centered
            candidate_rows.append(row)

    positions = pd.DataFrame(position_rows)
    candidates = pd.DataFrame(candidate_rows)
    return positions, candidates
