# Allie vs deeper Stockfish baseline

Generated: 2026-12-30T18:51:01+00:00  
Status: standalone experiment on the dev branch; not part of Lichess.

## Question

The first Allie comparison used a 60k-node Stockfish top-move baseline, while Lichess's broadcast study data reports server analysis at 5,000,000 nodes per move. On a held-out sample, does Allie still beat a 5M-node Stockfish top-move baseline?

## Setup

- Sample: 300 held-out test positions (100 per unseen test event) across Chennai Grand Masters (classical), Gashimov Memorial (blitz) and FIDE World Rapid Round 1 (rapid), sampled deterministically with seed 42.
- Deep baseline: Stockfish sf_19 - stockfish-windows-x86-64-universal.zip, 5,000,000 nodes per position, MultiPV 1, local CPU (12 threads); median latency 4883 ms/position.
- Predictors compared on the same positions: Stockfish 60k top move (experiment 1), Stockfish deep top move, and cached Allie 2.2 / Allie 2.3 pure-policy predictions (raw FIDE ratings, clocks, time control).

## Main results

| predictor | sample top-1 | gain vs deep 5M | wins/losses vs deep 5M | net vs deep | McNemar p vs deep | gain vs shallow 60k |
|---|---|---|---|---|---|---|
| Stockfish 19, 60k nodes (experiment 1 baseline) | 56.0% | +0.33 pp | 40/39 | +1 | 1.0000 | +0.00 pp |
| Stockfish 19, 5,000,000 nodes (deep baseline) | 55.7% | +0.00 pp | 0/0 | +0 | 1.0000 | -0.33 pp |
| allie-2.2 | 64.3% | +8.67 pp | 60/34 | +26 | 0.0095 | +8.33 pp |
| allie-2.3 | 65.3% | +9.67 pp | 63/34 | +29 | 0.0042 | +9.33 pp |

**Headline:** `allie-2.3` scored 65.3% vs 55.7% for the deep Stockfish top move (+9.67 percentage points; 63 positions won, 34 lost; exact McNemar p 0.0042).

**Reading:** Allie still beats the deeper engine baseline by a statistically significant margin on this sample. Together with the full-test-set result, this supports moving toward a maintainer proposal and architecture discussion.

Deep and shallow Stockfish disagreed on **125** of 300 sample positions; among disagreements, deep was right 39 times and shallow 40 times. Overall the deeper search changed top-1 accuracy by -0.33 pp on the sample.

### Sample accuracy by shallow-engine gap (rank 1 vs rank 2)

| shallow gap | positions | Stockfish 60k | Stockfish deep | allie-2.2 | allie-2.3 |
|---|---|---|---|---|---|
| <30 cp | 197 | 45.7% | 44.7% | 56.3% | 57.4% |
| 30-99 cp | 64 | 64.1% | 64.1% | 73.4% | 75.0% |
| >=100 cp | 37 | 94.6% | 97.3% | 89.2% | 89.2% |
| single candidate | 2 | 100.0% | 100.0% | 100.0% | 100.0% |

### Sample accuracy by unseen event

| event | positions | Stockfish 60k | Stockfish deep | allie-2.2 | allie-2.3 |
|---|---|---|---|---|---|
| Chennai Grand Masters 2026 (standard) | 100 | 56.0% | 51.0% | 60.0% | 62.0% |
| Vugar Gashimov Memorial 2026 \| Blitz (blitz) | 100 | 59.0% | 57.0% | 68.0% | 69.0% |
| FIDE World Rapid & Blitz Championships 2026 \| Rapid \| Open \| Boards 1-30 (rapid) | 100 | 53.0% | 59.0% | 65.0% | 65.0% |

## Caveats

- The deep baseline is run on a deterministic sample of 300 held-out test positions (100 per test event), not all 7,896; subgroup numbers are small.
- The deep baseline is Stockfish 19 at 5,000,000 nodes per move, MultiPV 1, local 12-thread CPU. Lichess broadcast study data reports 5,000,000 nodes/move server analysis; exact threads/hash differ.
- Allie predictions are the cached pure-policy (search=0) predictions from the previous experiment, using raw FIDE ratings.
- Allie 2.2/2.3 latency was measured in the earlier Docker run; deep Stockfish latency is measured locally while running the sample.

## Next steps

- If this holds on a larger sample (or the full 7,896 positions at a deeper budget), write the maintainer proposal and board mockup with the full-test Allie numbers and the deep-baseline sanity check.
- Engineering budget to present: Allie 2.3 int8 weights (2.3 GB), ~37 ms median per position on 8 CPU threads and ~12 s model load with cached weights in our Docker test; Lichess hosting/architecture still to be agreed.
