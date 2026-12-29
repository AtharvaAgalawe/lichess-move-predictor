# lichess-move-predictor

Experimental research repository for a proposed Lichess broadcast feature:
alongside the engine's top-move arrow on a live broadcast board, show a second
arrow for the move the player to move is most likely to play, conditioned on
their rating and the time they had at the start of the move (frozen while they
think).

This project is **not part of Lichess**, is not wired into `lila`, and is not
affiliated with Lichess. It is a standalone experiment.

## Status

The first experiment is complete (2026-12-26): a cheap reranker over
Stockfish's top-8 candidate moves did **not** meaningfully beat "always show
the engine's top move" on held-out top-level broadcasts.

- Test top-1 match with the actual move: **52.2%** for the best reranker vs
  **52.0%** for the engine's top move (+0.25 percentage points; 66 positions
  won, 46 lost; exact McNemar p = 0.072).
- Adding player rating and start-of-move clock features changed top-1 accuracy
  by at most **+0.14 pp** over the same models without them.
- The actual move was among the top-8 Stockfish candidates 94.6% of the time on
  test positions.

Full write-up: [`reports/RESULTS.md`](reports/RESULTS.md) ·
Machine-readable results: [`reports/results.json`](reports/results.json)

The next planned experiment is to evaluate a model with a real position-specific
human move policy (**Allie 2.2**) on the same held-out positions and compare it
against this baseline.

## Experiment 1 design

1. Fetch finished tier-4/5 broadcasts from the public Lichess Broadcast API.
2. Parse PGNs into positions, deriving each mover's clock at the start of the
   move from post-move `[%clk]` comments and the event increment.
3. Run Stockfish MultiPV over eligible positions to get candidate moves.
4. Train lightweight rerankers over those candidates and evaluate them on
   unseen events against the engine-top-move baseline.

Data filters: standard chess, both players FIDE-rated >= 2400, ply >= 8, valid
start-of-move clock. Six events are split by whole event into three training
events and three unseen test events (classical, rapid, blitz). The first run
used 718 parsed games and 21,335 eligible positions (13,439 train, 7,896 test).

The models compared were logistic regression and histogram gradient boosting,
each with and without rating/clock features, plus a conditional-logit softmax
reranker. Stockfish analysis used MultiPV 8 at 60k nodes per position.

## Reproduce

Requires Python 3.12+, [uv](https://docs.astral.sh/uv/) and network access to
`lichess.org` and GitHub (for the Stockfish release download).

```bash
uv sync

# 1. Download the configured broadcast events/rounds into data/raw/
uv run python -m move_predictor.fetch_events

# 2. Parse games into one JSONL row per half-move under data/processed/moves/
uv run python -m move_predictor.parse_pgns

# 3. Download Stockfish into tools/stockfish/
uv run python -m move_predictor.download_stockfish

# 4. Analyse eligible positions (resumable cache; ~12 min here with 8 engine threads)
uv run python -m move_predictor.analyse \
  --nodes 60000 --multipv 8 --threads 8 --tag sf19_mpv8_n60k

# 5. Train/evaluate rerankers and regenerate reports/RESULTS.md + results.json
uv run python -m move_predictor.experiment --engine-tag sf19_mpv8_n60k

# Tests
uv run pytest
```

The `--tag` / `--engine-tag` pair must match; the tagged cache under
`data/engine/` lets you rerun the experiment without re-analysing positions.
Raw data, engine binaries, caches and models are gitignored and re-downloadable.

## Project layout

```text
configs/events.toml          Curated events, train/test split, time controls
src/move_predictor/
  fetch_events.py            Polite cached Lichess Broadcast API downloader
  parse_pgns.py              PGN -> per-half-move dataset
  clocks.py                  Start-of-move clock derivation + validation
  download_stockfish.py      Official Stockfish binary downloader
  analyse.py                 Resumable Stockfish MultiPV candidate cache
  features.py                Candidate/context feature construction
  models.py                  Conditional-logit softmax reranker
  experiment.py              Training, evaluation, report generation
tests/                       Clock and model unit tests
reports/RESULTS.md           Human-readable experiment report
reports/results.json         Machine-readable metrics and breakdowns
```

## Data and attribution

Completed games come from public Lichess broadcasts (read-only API requests,
cached locally). Player names, FIDE ratings, clocks and engine evaluations are
as published there. Raw PGNs are not committed; `configs/events.toml` and the
download script make the dataset reproducible.

## License

No license has been chosen yet. Pick one before accepting external
contributions or reusing the code elsewhere.
