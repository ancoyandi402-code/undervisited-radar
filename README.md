[![b](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
![](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/ancoyandi402-code/undervisited-radar/rank.svg)
![](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/ancoyandi402-code/undervisited-radar/reward.svg)

# Undervisited Radar — Logistic Breakout Ranker

An entry for the make.fun bounty "Undervisited Radar: Rank the Next Roblox Breakout". Given a snapshot of Roblox games, it ranks the eligible games (under 25,000 visits) most likely to pass 100,000 total visits within 30 days. The model is a logistic regression over 23 hand-built features per game — recent sustained level, log-growth slopes over the last week and the full 14-day history, spike measures, a mechanistic "daily rate needed to reach 100k" term, and a 30-day projection of the current level growing at its recent slope — fitted on all eligible games from the 12 practice snapshots. A week rule adjusts the output: in a cold week (median log-slope below −0.015) it outputs an empty list, otherwise it returns the top 5, 8, or 10 games depending on how hot the week's overall growth climate is.

## Run locally

```sh
mkdir -p out
MAKEFUN_INPUT_DIR=<dir-with-one-.in-file> MAKEFUN_OUTPUT_DIR=out node main.ts
```

The answer is written to `out/<id>.out` as `{"ranked": ["g123", ...]}`.
