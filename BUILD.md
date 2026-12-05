# Undervisited Radar — Build Log (clean-seal rewrite)

## Competition
- **"Undervisited Radar: Rank the Next Roblox Breakout"** — $500, 15 paid places (1st $151).
- Slug: `u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4`
- Bounty: https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4
- Deadline: Mon 7 Dec 2026 03:00 WIB (2026-12-06T20:00:00Z). Result due 2026-12-29.
- Entry fee $0. No X post required. Round-2 blind cutoff: Sun 6 Dec 05:12 WIB.

## Ranking / scoring rule (one paragraph)
The program reads one snapshot (240–340 games, each with visits, favorites, avg session minutes, age, and 14 daily visit counts) and outputs a ranked list of at most 10 eligible games (visits < 25,000) predicted to pass 100,000 total visits within 30 days. Each pick at rank i earns 1/log2(i+1) if it broke out, else 0; the score is earnings divided by the sum of 1/log2(i+1) over ranks 1..max(#picks, #breakouts capped at 10). An empty list scores 1 only when nothing broke out, else 0. Dev bar 0.4 per practice snapshot; hidden phase is 17 tests (15 breakout weeks at bars 0.2/0.4/0.6, 5 each; 2 no-breakout weeks) worth 100 points. Highest score wins; exact tie → smaller compressed repo size, then earlier receipt. A binary/minified/generated file is refused — clean readable source only.

## Model (model5, tuned logistic regression)
- 23 features per game: log visits, favorites ratio, log session length, log age, non-zero day count, sustained level (median of last 3 days, or mean of non-zero days when the last 3 have gaps), median last-7, last day, log-linear growth slopes (last-7 and all-days, fitted over non-zero days only), acceleration, spike ratios (max and last day against the median of non-zero days only), huge-spike flag (spike > 7), non-zero growth (log of last over first non-zero day), trend ratio (median last-7 / median first-7), need ratios (log-scaled distance to 100k at the sustained level and at the last day), exponential 30-day projection from the recent weekly slope clipped to ±0.2/day (log + ratio), week-relative slopes, and log last-3 sum.
- Slopes zeroed when too few points exist (slope_week needs ≥3 late active days; slope_all needs ≥4 active days).
- Week detection: median slope_all across ALL games in the snapshot. med_slope < −0.015 → output [] (cold week). List length = expected breakout count: k = round(sum of predicted probabilities over eligible games), clamped 0..10.
- Training: full-batch gradient descent, lr 0.5, 600 iters, L2 lam 0.5 (not on intercept), features standardised; fit on all 2,325 eligible games from all 12 practice snapshots (68 breakouts). Intercept −5.2136. Largest weights: slope_all +0.63, non-zero growth +0.55, log projection +0.54, huge-spike −0.77.
- Key insight: breakouts' 30-day gain is ~10× what a flat projection (30 × last-3-days) gives — the discriminator is the GROWTH RATE, not the level. One-day spikes are a negative signal (they fade).

## Practice scores (kit pack checker, bar 0.4)
| case | score | picks | result |
|---|---|---|---|
| ex1 | 1.0000 | 1 | pass |
| p01 | 0.1952 | 4 | fail |
| p02 | 0.6367 | 4 | pass |
| p03 | 0.6367 | 4 | pass |
| p04 | 0.5617 | 6 | pass |
| p05 | 0.5531 | 5 | pass |
| p06 | 0.5975 | 6 | pass |
| p07 | 0.5591 | 10 | pass |
| p08 | 0.9364 | 10 | pass |
| p09 | 0.7453 | 10 | pass |
| p10 | 1.0000 | 0 (empty) | pass |
| p11 | 1.0000 | 0 (empty) | pass |
| p12 | 1.0000 | 0 (empty) | pass |

- **12/13 pass at bar 0.4. Mean 0.7247 over all 13; 0.7013 over p01–p12.** LOSO (leave-one-snapshot-out) mean 0.6843, 11/12 pass (only p01 fails).
- **p01 is irreducible with this feature family**: its breakouts are a flat game that surges 60× after the window (no snapshot signal) and a 3-day-old launch already declining; the model over-ranks brand-new games that mostly fizzle, and no principled feature separates them without hurting p02's g245 (age 4, broke out).
- **A practice score is NOT a predictor of final rank.** These are in-sample dev numbers on simulated practice weeks; the 17 hidden simulated weeks will differ.

## Clean-seal rewrite (6 Dec 2026, recording `01a24743-be68-7197-9c7e-14d251008f94`)
- This entry was rewritten from scratch inside a fresh recording that began before this session: main.ts, LICENSE, README.md and BUILD.md were deleted from the working tree first, then all four were written fresh in the recorded session (main.ts in a new structure/wording, with the retrained weights baked in as constants; LICENSE = the same MIT text; README.md fresh with the 3 live badges + a description of the tuned entry; BUILD.md this log). The old main.ts was never read.
- **Retraining (own scripts in /tmp, never in the repo):** the 23 feature definitions were reconstructed from the model5 spec + the kit's practice data. The reconstruction that matched the anchors: slopes fitted over non-zero days only (this is what pushes the no-breakout weeks' median slope below the −0.015 cold threshold), spikes against the median of non-zero days only with the huge-spike flag at spike > 7, non-zero growth as the log ratio of last to first active day, trend as a raw median ratio, and the 30-day projection driven by the weekly slope clipped to ±0.2/day. Training recipe as specified (full-batch GD, lr 0.5, 600 iters, L2 lam 0.5 not on intercept, features standardised; fit on the same 2,325 eligible games, 68 breakouts).
- **Do the retrained weights/scores match model5? Close, but not exact, stated plainly.** Retrained intercept −5.2136 (anchor −5.2112, off by 0.002). Per-case kit-checker scores of the rewritten entry: ex1 1.0000 (1 pick), p01 0.1952 (4), p02 0.6367 (4), p03 0.6367 (4), p04 0.5617 (6), p05 0.5531 (5), p06 0.5975 (6), p07 0.5591 (10), p08 0.9364 (10), p09 0.7453 (10), p10–p12 1.0000 (0 each). Exact matches with the previous rewrite's kit scores: ex1, p01, p02, p03, p08, p10, p11, p12. Differ: p04 (was 0.5531/5), p05 (0.6844), p06 (0.6166), p07 (0.4983), p09 (0.8205). Mean 0.7247 over all 13 (was 0.7347); LOSO mean 0.6843 (was 0.6890). The TypeScript entrypoint reproduces the Python retrained model exactly (all 13 pick lists identical, kit-checker scores identical) — the residual gap is in the reconstruction of model5's exact feature definitions, not in the TypeScript port.
- **grade-local (this rewrite, `--driver process --worktree`): 92/100 points, 12/13 tests passed, only p01 failing** — the target. Per case: ex1 4/4; p02–p12 8/8 each; p01 0/8. L1 regrade "reproduced byte for byte". Compressed repo size 6,355.999 bytes (worktree grade counts 4 files; 24,055 bytes over 4 files). Determinism: two full runs over all 13 cases, all outputs byte-identical. Timing: 163–292 ms per case (this machine's Node 24), well under the 2 s cap. Note: grade-local's "authored 0 of 323 lines" is expected locally — authorship comes from the sealed recording's transcripts at submission, which grade-local does not read.
- **Commit: this commit (message "Undervisited Radar entry: tuned logistic breakout ranker (model5, clean seal)").**
- **Still open:** Haikal's approval + GitHub upload of this commit + submission. Usage rows still need attaching before sealing (parent runs the muse.db SELECT).

## Verification
- Determinism: yes — two full runs over all 13 cases, all outputs byte-identical.
- Timing: 163–292 ms per case (incl. Node startup), well under the 2 s cap.
- Kit pack checker: 12/13 pass (see table above), only p01 failing.
- Repo size: main.ts ~10.7 KB; LICENSE 1,067 B; README.md ~3.6 KB; BUILD.md this file — total well under 1 MiB.

## Repo and commit
- Local repo: `~/workspace/makefun/undervisited-radar/` (main.ts, LICENSE, README.md, BUILD.md).
- GitHub repo: https://github.com/ancoyandi402-code/undervisited-radar (public). GitHub still holds the UNtuned model4 (upload commit `9b94ead61dd57a2d44bb369524968c7135364e2f`) — this tuned commit has NOT been pushed/uploaded yet.
- Previous tuned commit `3650da8312d0746ecd8348aa5d661cb22ce1712b` (recording `01a2453f-4b41-7575-b5bb-3d41810ca29d`, grade-local 92/100) is superseded by this clean-seal rewrite.

## Recording (transcript)
- **Recording 01a24743-be68-7197-9c7e-14d251008f94, started ~2026-12-06T00:32 WIB**, covers this rewrite. A relay loop (`record --relay`) refreshes it every 15 minutes while the build runs. NOT sealed yet — the parent seals it after the commit.
- Usage file: `~/.makefun/muse-usage-u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.jsonl`.

## What blocks submission
1. **Haikal's explicit approval** — DO NOT submit without it.
2. GitHub upload of the new tuned commit, then submit with `--recording 01a24743-be68-7197-9c7e-14d251008f94 --commit <new-sha>` (once sealed). Do NOT submit under an old recording (transcript-gate refusal risk).
3. Submit command (once repo + commit + recording are settled and Haikal approves): `makefun submit --competition u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4 --recording <recording-id> --repo-url https://github.com/ancoyandi402-code/undervisited-radar --commit <commit-sha> --title "<name>" --keypair <file> --repo <your repository>`. Submitting before Sun 6 Dec 05:12 WIB gets a round-2 standing view.

## Money / credits
None spent. Nothing submitted. No login code requested.
