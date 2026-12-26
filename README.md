# lichess-move-predictor (experiment)

Experimental, standalone research repo for a Lichess broadcast feature idea:

> Alongside the engine's top-move arrow on a live broadcast board, show a
> second arrow for the move the player to move is most likely to play, using
> their rating and the time they had at the start of the move (frozen while
> they think).

This repo is not part of Lichess and is not wired into `lila` yet. It exists to
answer one question first:

**Can a lightweight predictor, using engine candidate moves plus player rating
and start-of-move clock, beat "always predict the engine's top move" on
held-out top-level broadcast games?**

## First experiment

1. Fetch finished tier-4/5 broadcasts from the public Lichess Broadcast API.
2. Parse each PGN into positions, deriving the mover's clock at the start of
   each move from post-move `[%clk]` comments and the event increment.
3. Run Stockfish MultiPV on sampled positions to get candidate moves.
4. Train cheap reranker models over those candidates and evaluate them on
   unseen events against the engine-top-move baseline.

See [`reports/RESULTS.md`](reports/RESULTS.md) for the latest full report.

### First result (2026-12-26)

- 6 tier-4/5 broadcasts (classical, rapid, blitz), 688 parsed games.
- 21,335 eligible positions (13,439 train, 7,896 test) with both players FIDE
  rated >= 2400, ply >= 8, and a valid start-of-move clock.
- Stockfish 19, MultiPV 8 at 60k nodes: the actual move was in the candidate
  set 94.4% of the time; the engine's top move alone matched 52.0% of held-out
  test positions.
- Best learned reranker (`hgb_full`) matched 52.2% (+0.25 pp; 66 wins / 46
  losses vs engine top; exact McNemar p = 0.072) — **not a meaningful win**.
- Adding rating and start-of-move clock features changed top-1 by only +0.04 pp
  (logistic) and +0.14 pp (gradient boosting) over the same models without them.

**Takeaway:** a small feature reranker over Stockfish's top-8 moves is not
enough to justify adding a second arrow. The next experiment is to run a model
with a real position-specific human policy (Allie 2.2) on the same held-out
positions and compare it against this baseline.

## Setup

Requires Python 3.12+, [uv](https://docs.astral.sh/uv/) and network access to
`lichess.org`.

```bash
uv sync
uv run python -m move_predictor.fetch_events
uv run python -m move_predictor.download_stockfish
```

Raw data, engine binaries and models are gitignored; everything is
re-downloadable with the commands above.

## Commands

```bash
# Download configured events/rounds (cached under data/raw/)
uv run python -m move_predictor.fetch_events

# Parse games into move-level JSONL (one row per half-move)
uv run python -m move_predictor.parse_pgns

# Download Stockfish into tools/stockfish/
uv run python -m move_predictor.download_stockfish

# Analyse sampled positions with Stockfish MultiPV (resumable, cached)
uv run python -m move_predictor.analyse

# Train/evaluate rerankers and write reports/RESULTS.md
uv run python -m move_predictor.experiment

# Tests
uv run pytest
```

## Data source

Completed games come from Lichess broadcasts (public API, read-only requests,
cached locally). Player names, FIDE ratings, clocks and engine evaluations are
as published there. This project is independent and not affiliated with
Lichess.
