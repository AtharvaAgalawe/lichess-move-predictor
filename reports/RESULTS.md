# Experiment results: top-level broadcast move prediction

Generated: 2026-12-29T20:21:56+00:00  
Status: preliminary standalone experiment, not a final model and not part of Lichess.

## Question

On held-out top-level Lichess broadcast positions, can a cheap reranker over Stockfish candidate moves beat "always predict Stockfish's top move" when given player rating and the clock at the start of the move?

## Setup

- Events: tier-4/5 Lichess broadcasts from `configs/events.toml`; both players rated >= 2400 (FIDE), moves from ply 8 onward.
- Engine: Stockfish sf_19 - stockfish-windows-x86-64-universal.zip via python-chess; MultiPV 8, 60k nodes per position, mean 34 ms/position on this machine.
- Dataset after filtering: 21335 positions total (13439 train, 7896 test); actual move in top-8 candidates: 94.2% train, 94.6% test.
- Clock rule: start-of-move clock = mover's previous post-move clock + event increment (first move: base time); rows where post-clock exceeds start-clock are dropped.
- Split: by whole event; test events are unseen tournaments (Chennai Grand Masters, Gashimov Blitz, FIDE World Rapid R1).

### Events

| split | time control | tier | event | base+inc |
|---|---|---|---|---|
| train | standard | tier 4 | Chessfestival Groningen 2026 \| Open A | 90+30 |
| train | rapid | tier 5 | Tata Steel India Rapid & Blitz 2026 \| Rapid Men | 15+10 |
| train | blitz | tier 5 | Tata Steel India Rapid & Blitz 2026 \| Blitz Men | 3+2 |
| test | standard | tier 5 | Chennai Grand Masters 2026 | 90+30 |
| test | blitz | tier 4 | Vugar Gashimov Memorial 2026 \| Blitz | 3+2 |
| test | rapid | tier 5 | FIDE World Rapid & Blitz Championships 2026 \| Rapid \| Open \| Boards 1-30 | 15+10 |

## Main results (top-1 match with the actual move)

| model | test top-1 (all) | test top-1 (covered) | wins/losses vs engine top | net gain (positions) | McNemar exact p | mean P(actual) covered | train top-1 (covered) |
|---|---|---|---|---|---|---|---|
| engine_top (always rank 1) | 52.0% | 54.9% | 0/0 | +0 | 1.0000 | – | 53.3% |
| logreg_engine_only | 51.9% | 54.9% | 32/38 | -6 | 0.5504 | 56.1% | 53.4% |
| logreg_full | 51.9% | 54.9% | 36/39 | -3 | 0.8176 | 56.8% | 53.5% |
| hgb_engine_only | 52.1% | 55.1% | 55/46 | +9 | 0.4262 | 56.8% | 54.4% |
| hgb_full | 52.2% | 55.2% | 66/46 | +20 | 0.0721 | 57.2% | 54.7% |
| conditional_logit_full | 51.5% | 54.4% | 153/193 | -40 | 0.0359 | 62.2% | 53.6% |

**Headline:** the best learned reranker, `hgb_full`, scored 52.2% top-1 on test positions versus 52.0% for the engine's top move: +0.25 percentage points (66 positions won, 46 lost; exact McNemar p = 0.072). This is not a statistically significant improvement over always showing the engine's top move.

### Test accuracy by time control

| time control | positions | top-8 coverage | engine top move | logreg_full | hgb_full | conditional_logit_full |
|---|---|---|---|---|---|---|
| standard | 2504 | 95.2% | 55.4% | 55.4% | 55.7% | 55.1% |
| rapid | 2828 | 94.6% | 51.1% | 51.2% | 51.3% | 50.5% |
| blitz | 2564 | 94.0% | 49.6% | 49.5% | 49.8% | 48.9% |

### Test accuracy by clock at start of move

| start clock | positions | top-8 coverage | engine top move | logreg_full | hgb_full | conditional_logit_full |
|---|---|---|---|---|---|---|
| <15s | 751 | 93.6% | 46.7% | 46.1% | 46.6% | 45.9% |
| 15-60s | 1499 | 94.5% | 52.7% | 52.6% | 53.2% | 52.5% |
| 1-5m | 2554 | 95.2% | 51.9% | 51.7% | 51.9% | 50.7% |
| 5-15m | 1260 | 94.4% | 50.1% | 50.5% | 50.7% | 50.5% |
| 15-60m | 1072 | 94.3% | 54.3% | 54.5% | 54.5% | 54.1% |
| >=60m | 760 | 94.9% | 55.9% | 55.9% | 56.3% | 55.3% |

### Test accuracy by mover FIDE rating

| mover rating | positions | top-8 coverage | engine top move | logreg_full | hgb_full | conditional_logit_full |
|---|---|---|---|---|---|---|
| <2500 | 908 | 95.2% | 49.6% | 49.8% | 49.9% | 47.9% |
| 2500-2599 | 1709 | 93.9% | 48.9% | 48.6% | 48.9% | 48.0% |
| 2600-2699 | 2373 | 94.8% | 51.4% | 51.3% | 51.9% | 51.2% |
| >=2700 | 2906 | 94.7% | 55.0% | 55.1% | 55.2% | 54.8% |

### Test accuracy by engine gap between rank 1 and rank 2

| engine gap | positions | top-8 coverage | engine top move | logreg_full | hgb_full | conditional_logit_full |
|---|---|---|---|---|---|---|
| <30 cp | 5066 | 93.4% | 41.4% | 41.3% | 41.8% | 40.8% |
| 30-99 cp | 1649 | 95.5% | 59.9% | 59.9% | 59.8% | 59.4% |
| >=100 cp | 1143 | 98.8% | 85.8% | 85.8% | 85.9% | 85.7% |
| single candidate | 38 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |

### Test accuracy by unseen event

| event | positions | top-8 coverage | engine top move | logreg_full | hgb_full | conditional_logit_full |
|---|---|---|---|---|---|---|
| Chennai Grand Masters 2026 (standard) | 2504 | 95.2% | 55.4% | 55.4% | 55.7% | 55.1% |
| Vugar Gashimov Memorial 2026 \| Blitz (blitz) | 2564 | 94.0% | 49.6% | 49.5% | 49.8% | 48.9% |
| FIDE World Rapid & Blitz Championships 2026 \| Rapid \| Open \| Boards 1-30 (rapid) | 2828 | 94.6% | 51.1% | 51.2% | 51.3% | 50.5% |

## What the ablations say

- logistic regression: engine/move features only 51.90% -> full (adds rating, clock, interactions) 51.94% (+0.04 pp).
- histogram gradient boosting: engine/move features only 52.09% -> full (adds rating, clock, interactions) 52.23% (+0.14 pp).

## Interpretation

- Always showing Stockfish's top move (at 60k nodes) matched 52.0% of the held-out moves; the actual move was among the top-8 candidates 94.6% of the time.
- The best reranker changed the pick on 112 test positions, winning 66 and losing 46; that is noise-level, not a reliable gain.
- Adding FIDE rating and start-of-move clock features changed top-1 accuracy by only +0.04 pp for logistic regression and +0.14 pp for gradient boosting. In this setup, knowing the player's rating and clock did not make a cheap candidate reranker meaningfully better.
- Conclusion of this experiment: a small feature reranker over Stockfish's top-8 moves is **not** enough to justify a second arrow. The next test is a model with a real position-specific human policy (Allie 2.2). If that also fails to beat the engine baseline on held-out broadcasts, the feature should not be pursued.

## Caveats

- FIDE ratings from broadcasts are used directly; models such as Allie/Maia are trained on Lichess ratings.
- Only 6 events are included in this first run; each test time control is a single unseen event, so per-event and per-time-control numbers are noisy and event style can matter.
- Predictions are restricted to Stockfish's top-8 MultiPV candidates at 60k nodes; out-of-candidate moves count as misses.
- The engine baseline is Stockfish at the same 60k-node budget, not Lichess's deeper server analysis; beating (or failing to beat) this baseline does not directly prove the same against the live broadcast arrow.
- Clock at start of move is derived from previous post-move clock + increment; move-1 rows with feed offsets are excluded by the non-negative think-time check.
- This is an exploratory experiment, not a merged Lichess feature or a calibration study.

## Next steps

- Run Allie 2.2 on the same held-out positions (and ideally the same candidate coverage) and compare top-1 accuracy, time-pressure/rating breakdowns, and CPU latency against this engine baseline.
- Check whether Allie's ratings need calibration before feeding FIDE ratings, and whether its clock inputs should be mapped to time-control-relative values.
- Expand the event set and use event-level cross-validation before treating any gain as reliable.
- Only if a predictor clearly beats the baseline should we prototype the UI arrow and pitch it to maintainers.
