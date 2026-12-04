# Undervisited Radar: Rank the Next Roblox Breakout

[![make.fun bounty](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/emasinves0-commits/undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/emasinves0-commits/undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

An offline forecaster for the make.fun bounty above. For each snapshot it reads
`/input/<id>.in` (or `$MAKEFUN_INPUT_DIR`) and writes a ranked shortlist of at
most 10 game ids to `/output/<id>.out` (or `$MAKEFUN_OUTPUT_DIR`): the games
under 25,000 total visits most likely to pass 100,000 visits within 30 days.
An empty list is written when the week looks like one where nothing breaks out.

## How it works

1. **Features per game** — current level, robust log-growth (slope with the
   peak day excluded, so one-day spikes cannot masquerade as growth), growth
   consistency, spike shape (peak ratio, retention, post-peak decay), staying
   power (favorites share and session length), launch age, and decayed-growth
   projections of 30-day visits measured against the distance to 100,000.
   A week-level feature measures platform drift from established games
   (median log ratio of last-7 to first-7 daily visits among games with at
   least 25,000 visits), which separates viral, normal, quiet and empty weeks.
2. **Probability model** — a blend of gradient-boosted trees (weight 0.65) and
   logistic regression, fitted offline on the kit's 12 public practice
   snapshots with their published breakouts. Fitted parameters live in
   `weights.json`; `main.py` is pure Python standard library.
3. **List-length choice** — for each candidate list length 0–10, the exact
   distribution of the contest score is enumerated over the predicted
   probabilities (Poisson-binomial for unpicked games), valuing passes at the
   0.2/0.4/0.6 bars on breakout weeks and the empty-list pass on empty weeks,
   with a drift-based prior for an empty week. Short precise lists win quiet
   weeks; full lists win viral weeks; silence wins empty weeks.

## Validation

Leave-one-snapshot-out on the 12 practice snapshots (train on 11, predict the
held-out week, hidden-test weighting): **88/100 expected points**, including
all three empty weeks correctly left blank. The shipped model is then refitted
on all 12 snapshots; on those same public examples it scores 92/100 dev points
(the sponsor example `ex1` passes with `g114` alone). Every case runs in
under 0.7 s locally and produces byte-identical output across repeated runs.

## Run locally

```sh
mkdir -p in out
cp <kit>/examples/reference/p08.in in/
MAKEFUN_INPUT_DIR=in MAKEFUN_OUTPUT_DIR=out python3 main.py
cat out/p08.out
```

## Files

- `main.py` — the entry program (Python 3.13, standard library only).
- `weights.json` — fitted model parameters (trees, logistic coefficients).
- `LICENSE` — MIT.
