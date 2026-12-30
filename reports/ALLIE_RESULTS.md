# Allie evaluation on held-out top-level broadcasts

Generated: 2026-12-30T18:52:01+00:00  
Status: standalone experiment on the dev branch; not part of Lichess.

## Question

On the same held-out top-level broadcast positions as the first experiment, does Allie (a position-specific human move model conditioned on both ratings, time control and clocks) predict the next move more accurately than always showing Stockfish's top move?

## Setup

- Positions: 7896 held-out test positions from the first experiment (both players FIDE-rated >= 2400, ply >= 8, valid start-of-move clock; three unseen events: Chennai Grand Masters classical, Gashimov Memorial blitz, FIDE World Rapid Round 1).
- Engine baseline: Stockfish 19 top move, MultiPV 8 at 60k nodes, from the first experiment: **52.0%** top-1 on all 7896 test positions.
- Allie: pure policy (search=0), CPU Rust engine inside Docker; inputs are all previous moves, their PGN post-move clocks, both players' FIDE ratings and the event time control. No current/future move information is used. Each position is scored on top-1 match with the actual move.

## Main results

| predictor | test top-1 | engine top-1 (same rows) | gain vs engine | wins/losses vs engine | net positions | McNemar exact p | mean P(actual) | NLL | median latency |
|---|---|---|---|---|---|---|---|---|---|
| allie-2.2 (yimingzhang/allie-2.2) | 61.8% | 52.0% | +9.78 pp | 1742/970 | +772 | <0.0001 | 50.6% | 1.080 | 23.1 ms |
| allie-2.3 (yimingzhang/allie-2.3) | 62.6% | 52.0% | +10.59 pp | 1770/934 | +836 | <0.0001 | 51.5% | 1.054 | 36.9 ms |

**Headline:** `allie-2.3` scored 62.6% top-1 vs 52.0% for the engine's top move (+10.59 percentage points; 1770 positions won, 934 lost; exact McNemar p <0.0001).

**Reading:** Allie clearly beats always showing the engine's top move on this test set. That is evidence the human-move arrow idea is worth pursuing, subject to rating calibration and checking against Lichess's deeper engine analysis.

### Where the models disagree with the engine

| predictor | both correct | only Allie correct (wins) | only engine correct (losses) | both wrong | Allie top outside engine top-8 |
|---|---|---|---|---|---|
| allie-2.2 | 3134 | 1742 | 970 | 2050 | 470 (110 wins) |
| allie-2.3 | 3170 | 1770 | 934 | 2022 | 462 (115 wins) |

### Interpretation

- Allie's gain comes mostly from positions where the engine's top two moves are close. When the rank-1 vs rank-2 gap is < 30 cp, the engine top move matches 41.4% of moves while `allie-2.3` matches 57.2%.
- When the engine has a clear best move (gap >= 100 cp), the engine top move is still slightly more accurate (85.8% vs 83.9%). A second arrow would be most useful as a 'human practical choice' signal in non-forced positions, not as a replacement for the engine arrow.
- The improvement holds across all three time controls, all start-clock buckets and all rating buckets in the tables below; see the report caveats before generalising.

### Top-1 accuracy by time control

| time control | positions | engine top | allie-2.2 | allie-2.3 |
|---|---|---|---|---|
| standard | 2504 | 55.4% | 63.4% | 63.6% |
| rapid | 2828 | 51.1% | 60.5% | 61.4% |
| blitz | 2564 | 49.6% | 61.5% | 62.9% |

### Top-1 accuracy by start-of-move clock

| start clock | positions | engine top | allie-2.2 | allie-2.3 |
|---|---|---|---|---|
| <15s | 751 | 46.7% | 62.1% | 63.8% |
| 15-60s | 1499 | 52.7% | 61.4% | 61.6% |
| 1-5m | 2554 | 51.9% | 62.2% | 63.5% |
| 5-15m | 1260 | 50.1% | 58.8% | 59.8% |
| 15-60m | 1072 | 54.3% | 61.3% | 61.2% |
| >=60m | 760 | 55.9% | 66.3% | 66.7% |

### Top-1 accuracy by mover FIDE rating

| mover rating | positions | engine top | allie-2.2 | allie-2.3 |
|---|---|---|---|---|
| <2500 | 908 | 49.6% | 60.1% | 61.1% |
| 2500-2599 | 1709 | 48.9% | 60.0% | 60.9% |
| 2600-2699 | 2373 | 51.4% | 61.9% | 63.3% |
| >=2700 | 2906 | 55.0% | 63.1% | 63.4% |

### Top-1 accuracy by engine gap between rank 1 and rank 2

| engine gap | positions | engine top | allie-2.2 | allie-2.3 |
|---|---|---|---|---|
| <30 cp | 5066 | 41.4% | 56.3% | 57.2% |
| 30-99 cp | 1649 | 59.9% | 62.3% | 63.5% |
| >=100 cp | 1143 | 85.8% | 83.6% | 83.9% |
| single candidate | 38 | 100.0% | 100.0% | 100.0% |

### Top-1 accuracy by unseen event

| event | positions | engine top | allie-2.2 | allie-2.3 |
|---|---|---|---|---|
| Chennai Grand Masters 2026 (standard) | 2504 | 55.4% | 63.4% | 63.6% |
| Vugar Gashimov Memorial 2026 \| Blitz (blitz) | 2564 | 49.6% | 61.5% | 62.9% |
| FIDE World Rapid & Blitz Championships 2026 \| Rapid \| Open \| Boards 1-30 (rapid) | 2828 | 51.1% | 60.5% | 61.4% |

## Caveats

- Broadcast FIDE ratings are used directly, because the target games are OTB tournaments; no FIDE-to-Lichess rating mapping was applied. Allie's model card describes a Lichess rating scale, so the raw FIDE values are a deliberate scope choice rather than calibrated model input.
- Only three unseen test events are used (one per time control: classical, rapid, blitz), so subgroup numbers are noisy and event style can matter.
- The engine baseline is Stockfish's top move at 60k nodes from the first experiment, not Lichess's deeper live broadcast analysis.
- Allie predictions here include no tree search (search=0) and no rating calibration; Allie 2.3S or calibrated ratings may score differently.
- Clock inputs are the PGN post-move clocks of previous moves only; the current move and future clocks are never passed. The mover's start-of-move clock is derived by Allie from those clocks and the event increment.
- Latency was measured in a CPU-only Docker container with 8 engine threads, processing positions in game order so a single game's session is reused; first-call model loading is excluded.

## Next steps

- Deep-baseline follow-up: see `reports/DEEP_ENGINE_RESULTS.md` for a 300-position check against Stockfish 19 at 5,000,000 nodes per move (closer to Lichess's server analysis budget).
- Next: write a concise maintainer proposal with a board mockup, accuracy numbers, and the hosting/latency budget (2.3 GB int8 weights, ~37 ms median per position on 8 CPU threads here).
- Remaining engineering questions: hosting cost and reliability, licensing (Allie is MIT), and whether prediction runs in a Lichess service or client-side.
