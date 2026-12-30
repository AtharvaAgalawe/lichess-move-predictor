# lichess-move-predictor

Experimental research repository for a proposed Lichess broadcast feature:
alongside the engine's top-move arrow on a live broadcast board, show a second
arrow for the move the player to move is most likely to play, conditioned on
their rating and the time they had at the start of the move (frozen while they
think).

This project is **not part of Lichess**, is not wired into `lila`, and is not
affiliated with Lichess. It is a standalone experiment on the `dev` branch.

## Status

Three experiments are complete on held-out top-level broadcast positions from
three unseen events (7,896 test positions for the full comparison):

| Experiment | Test top-1 match | vs engine top move |
|---|---:|---:|
| Stockfish 19 top move (60k nodes, MultiPV 8) | 52.0% | — |
| Cheap reranker over Stockfish top-8 candidates (`hgb_full`) | 52.2% | +0.25 pp (not significant, p = 0.072) |
| **Allie 2.2** (pure policy, FIDE ratings) | **61.8%** | **+9.78 pp** (p < 0.0001) |
| **Allie 2.3** (pure policy, FIDE ratings) | **62.6%** | **+10.59 pp** (p < 0.0001) |

- Experiment 1 (negative): a lightweight feature reranker using rating and
  start-of-move clock features did **not** meaningfully beat always showing the
  engine's top move. Report: [`reports/RESULTS.md`](reports/RESULTS.md).
- Experiment 2 (positive signal): Allie 2.3 predicts the actual move 62.6% of
  the time, winning 1,770 positions and losing 934 against the engine-top
  baseline (exact McNemar p < 0.0001). Its gain is concentrated in non-forced
  positions: when the engine's top two moves are within 30 cp, Allie 2.3
  matches 57.2% vs 41.4% for the engine top move; when the gap is >= 100 cp,
  the engine top move is still slightly better (85.8% vs 83.9%).
  Report: [`reports/ALLIE_RESULTS.md`](reports/ALLIE_RESULTS.md).
- Experiment 3 (deep-baseline check): on a 300-position held-out sample,
  Stockfish 19 at 5,000,000 nodes/move (the node budget Lichess reports for
  broadcast server analysis) matches 55.7% vs **65.3%** for Allie 2.3
  (+9.67 pp; 63 wins, 34 losses; exact McNemar p = 0.0042). Deep search changed
  the top move on 125/300 positions but did not improve top-1 accuracy on the
  sample (55.7% vs 56.0% at 60k nodes).
  Report: [`reports/DEEP_ENGINE_RESULTS.md`](reports/DEEP_ENGINE_RESULTS.md).

Ratings are the raw **FIDE** ratings from the broadcasts, which is deliberate:
the target games are OTB tournaments. Only three test events are used (one per
time control), Allie ran without tree search, and the full 7,896-position engine
baseline is 60k-node Stockfish (Experiment 3 checks a 5M-node baseline on a
300-position sample).

The maintainer proposal and board mockup are drafted:

- [Maintainer proposal](docs/maintainer-proposal.md) (includes evidence, UX rules,
  technical sketch and open questions)
- [Board mockup PNG](mockups/broadcast-prediction-arrow.png) ·
  [self-contained HTML mockup](mockups/broadcast-prediction-arrow.html)
- [Short post draft for Lichess forum / Discord](docs/maintainer-post.md)

Next step: review and post the proposal for maintainer feedback before writing
any `lila` pull request.

## Experiments

### Experiment 1: cheap candidate rerankers

1. Fetch finished tier-4/5 broadcasts from the public Lichess Broadcast API.
2. Parse PGNs into positions, deriving each mover's clock at the start of the
   move from post-move `[%clk]` comments and the event increment.
3. Run Stockfish MultiPV over eligible positions to get candidate moves.
4. Train lightweight rerankers over those candidates and evaluate them on
   unseen events against the engine-top-move baseline.

Data filters: standard chess, both players FIDE-rated >= 2400, ply >= 8, valid
start-of-move clock. Six events are split by whole event into three training
events and three unseen test events (classical, rapid, blitz): 718 parsed games
and 21,335 eligible positions (13,439 train, 7,896 test).

Models compared: logistic regression and histogram gradient boosting, each with
and without rating/clock features, plus a conditional-logit softmax reranker.
Stockfish analysis used MultiPV 8 at 60k nodes per position.

### Experiment 2: Allie

Allie (https://github.com/y0mingzhang/allie, MIT) is a human-move model
conditioned on the game history, both ratings, time control and clocks. We ran
Allie 2.3 (2.3 GB int8 weights in this run) and Allie 2.2 (0.8 GB) on the same
7,896 test positions with search disabled (`search=0`), using a CPU-only Docker
container and Allie's Rust engine.

For each position, Allie receives only:

- all moves before the position (UCI),
- the PGN post-move clocks of those moves,
- both players' FIDE ratings as published in the broadcast,
- the event time control (base + increment in seconds),

and returns its full move-probability distribution. No current or future move
information is passed. Inference took a median 36.9 ms per position for Allie
2.3 and 23.1 ms for Allie 2.2 (8 CPU threads, positions processed in game order
so a game's session is reused; model loading excluded).

### Experiment 3: deeper Stockfish baseline

Lichess broadcast study data reported server analysis at 5,000,000 nodes per
move, so we checked whether Allie's edge was an artefact of the 60k-node engine
baseline. We sampled 300 held-out test positions (100 per unseen event,
deterministic seed 42) and ran Stockfish 19 at 5,000,000 nodes/move (MultiPV 1,
12 local CPU threads, median 4.9 s per position).

| Predictor on the same 300 positions | Top-1 match |
|---|---:|
| Stockfish 19, 60k nodes (Experiment 1 baseline) | 56.0% |
| Stockfish 19, 5,000,000 nodes (deep baseline) | 55.7% |
| Allie 2.2, pure policy | 64.3% |
| **Allie 2.3, pure policy** | **65.3%** |

Allie 2.3 still beats the deep engine top move by +9.67 pp (63 wins, 34 losses,
exact McNemar p = 0.0042) and stayed ahead on all three events (classical 62%
vs 51%, blitz 69% vs 57%, rapid 65% vs 59%). The deeper search changed its top
move on 125/300 positions, but that did not improve top-1 accuracy (55.7% vs
56.0%): moving closer to the engine's best move is not the same as moving closer
to what the human played. The sample is small (300 positions) and local engine
threads/hash differ from Lichess's server, so this is a sanity check rather than
a replacement for the full-test report.

## Reproduce

Requires Python 3.12+, [uv](https://docs.astral.sh/uv/) and network access to
`lichess.org`, Hugging Face and GitHub. Allie evaluation additionally requires
Docker (the image is Linux x86-64; ~1.3 GB image plus ~3.1 GB of model weights
cached under gitignored `tools/hf-cache/`).

### First experiment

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

### Allie evaluation

```bash
# Build the pinned CPU-only Allie container (includes Rust engine; one-off)
docker build -t allie-eval:latest scripts/allie

# Run Allie 2.3 (default) or 2.2 on the same held-out test positions.
# Windows PowerShell:
powershell -ExecutionPolicy Bypass -File scripts/allie/run.ps1
powershell -ExecutionPolicy Bypass -File scripts/allie/run.ps1 -Model yimingzhang/allie-2.2

# Linux/macOS:
scripts/allie/run.sh
MODEL=yimingzhang/allie-2.2 scripts/allie/run.sh

# Compare with the engine baseline and regenerate reports/ALLIE_RESULTS.md
uv run python -m move_predictor.allie_report --engine-tag sf19_mpv8_n60k
```

Allie outputs are cached under `data/processed/allie/` and can be re-read by
`allie_report` without rerunning inference. Raw FIDE ratings are passed
directly because the target games are OTB broadcasts.

### Deep Stockfish baseline

```bash
# Analyse 300 held-out positions (100 per test event) at 5M nodes/move (~23 min here)
uv run python -m move_predictor.deep_baseline run \
  --per-event 100 --seed 42 --nodes 5000000 --threads 12 --hash-mb 512 \
  --tag deep_sf19_mpv1_n5m_s100

# Compare with Allie and regenerate reports/DEEP_ENGINE_RESULTS.md + deep_engine_results.json
uv run python -m move_predictor.deep_baseline report \
  --shallow-tag sf19_mpv8_n60k --deep-tag deep_sf19_mpv1_n5m_s100
```

The deep-engine cache is resumable under `data/engine/`.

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
  experiment.py              Experiment 1 training, evaluation, report
  allie_eval.py              Allie inference runner (runs in Allie's container)
  allie_report.py            Allie vs engine baseline comparison + report
  deep_baseline.py           Deep Stockfish sample + Allie comparison report
scripts/allie/
  Dockerfile                 CPU-only Allie environment, pinned Allie commit
  run.ps1 / run.sh           Container wrappers for Allie inference
mockups/
  example.json               Real held-out position used in the mockup
  generate_mockup.py         Regenerates the self-contained HTML mockup
  broadcast-prediction-arrow.html / .png
docs/
  maintainer-proposal.md     Full proposal for Lichess maintainers
  maintainer-post.md         Short draft post for forum / Discord
tests/                       Clock and model unit tests
reports/RESULTS.md           Experiment 1 report
reports/results.json         Experiment 1 metrics and breakdowns
reports/ALLIE_RESULTS.md     Experiment 2 report
reports/allie_results.json   Experiment 2 metrics and breakdowns
reports/DEEP_ENGINE_RESULTS.md   Experiment 3 report
reports/deep_engine_results.json Experiment 3 metrics and breakdowns
```

## Data and attribution

Completed games come from public Lichess broadcasts (read-only API requests,
cached locally). Player names, FIDE ratings, clocks and engine evaluations are
as published there. Raw PGNs, engine binaries, caches, model weights and Allie
outputs are gitignored; `configs/events.toml` and the commands above make the
results reproducible.

Allie is a separate MIT-licensed project by its authors
(https://github.com/y0mingzhang/allie); this repository only calls it for
evaluation.

## License

No license has been chosen yet for this repository. Pick one before accepting
external contributions or reusing the code elsewhere.
