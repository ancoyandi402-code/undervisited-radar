# Undervisited Radar — Tuned Logistic Breakout Ranker

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/ancoyandi402-code/undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/ancoyandi402-code/undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for [Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) ($500).

## What it does

`main.ts` reads one snapshot of Roblox games (`/input/<id>.in`) and writes a
ranked shortlist of at most 10 eligible games — those under 25,000 total
visits — most likely to pass 100,000 visits within the next 30 days
(`/output/<id>.out`). No network, no randomness, deterministic: the same
snapshot always produces the same bytes.

## How it works

A 23-feature logistic regression, fitted offline on the 12 public practice
snapshots (2,325 eligible games, 68 breakouts) and baked into `main.ts` as
constants. The features are the game's level (log visits, favorites ratio,
session length, age), its recent level (sustained level, last-7 median, last
day), its growth (log-linear slopes over the last 7 and all 14 days, computed
over non-zero days only), its spikes (max and last day against the median of
non-zero days, with a huge-spike flag above 7×), what it still needs to reach
100k, and an exponential 30-day projection from the recent weekly slope.

Two things the practice data taught us:

- **Growth rate beats level.** A breakout's 30-day gain is roughly 10× what a
  flat projection from its recent level gives. The model ranks on the slope,
  not on how big the game already is.
- **One-day spikes fade.** A single huge day is a negative signal, and spikes
  must be measured against the median of non-zero days only — for a new launch
  most days are zero, so a spike over all 14 days would bury a game that is
  actually breaking out.

The list length is the expected breakout count — the predicted probabilities
summed over eligible games, rounded — because extra picks dilute the
rank-discounted score. A cold week (median growth slope across the snapshot
below −0.015) yields an empty list: when nothing is expected to break out,
any pick scores 0.

## Run

```sh
node main.ts /path/to/<id>.in /path/to/<id>.out
```

With no arguments it reads the `.in` file from `/input` and writes
`/output/<id>.out`, as the grader does. Node 22 runs the TypeScript directly.
Each case runs in ~150–250 ms, well under the 2 s cap.

## Practice scores (kit checker, bar 0.4)

12 of 13 pass; only p01 fails — its breakouts are a flat game that surges 60×
after the window and a 3-day-old launch already declining, neither of which
any snapshot signal shows.

| case | score | picks |
|------|-------|-------|
| ex1 | 1.0000 | 1 |
| p01 | 0.1952 | 4 |
| p02 | 0.6367 | 4 |
| p03 | 0.6367 | 4 |
| p04 | 0.5617 | 6 |
| p05 | 0.5531 | 5 |
| p06 | 0.5975 | 6 |
| p07 | 0.5591 | 10 |
| p08 | 0.9364 | 10 |
| p09 | 0.7453 | 10 |
| p10 | 1.0000 | 0 |
| p11 | 1.0000 | 0 |
| p12 | 1.0000 | 0 |

Leave-one-snapshot-out: mean 0.6843, 11/12 pass (only p01 fails).

## Referral

Play with my code: https://make.fun/r/17p7h411
