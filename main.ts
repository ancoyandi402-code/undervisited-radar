// Undervisited Radar — tuned logistic breakout ranker (model5, clean-seal rewrite).
//
// Reads one Roblox snapshot (/input/<id>.in) and writes a ranked shortlist of
// at most 10 eligible games (< 25,000 visits) most likely to pass 100,000 total
// visits within 30 days, to /output/<id>.out.
//
// Method: a 23-feature logistic regression, fitted offline on the 12 public
// practice snapshots (2,325 eligible games, 68 breakouts). The discriminator
// is the growth rate, not the level: a game's 30-day gain is roughly ten times
// what a flat projection from its recent level would give, while a one-day
// spike that fades is a negative signal. The list length is the expected
// breakout count (the probabilities summed over eligible games, rounded),
// because extra picks dilute the rank-discounted score. A week whose median
// growth slope is cold (< -0.015) yields an empty list.
//
// Deterministic: no randomness, no network, no clock, no file reads besides
// the one snapshot. Node 22 runs this file directly.

import { readdirSync, readFileSync, writeFileSync, mkdirSync, existsSync } from "node:fs";
import { join, basename } from "node:path";

// ---------------------------------------------------------------------------
// Fitted constants (logistic regression, full-batch gradient descent,
// lr 0.5, 600 iterations, L2 lambda 0.5, features standardised).
// Intercept -5.2136. Trained on the 12 practice snapshots only.
// ---------------------------------------------------------------------------

const MEANS = [
  8.06029058782559, 0.052467210006016916, 2.557691832527364, 3.6516849955654798,
  11.931612903225806, 4.699263752253698, 4.084460925793641, 4.727516067341359,
  0.014250967803909931, 0.01519093021990861, -0.0009399624159987353,
  3.502780117036219, 1.7561933832049563, 0.09806451612903226, 0.18182902096681128,
  58.39455687929856, 6.781614127766954, 6.753898439689052, 9.470318955609276,
  1.379265141958804, 0.014084494458565827, 0.014833033500464374, 5.790996679385027,
];

const SCALES = [
  1.3149902098839394, 0.029846974926636672, 0.557380543369241, 1.480906495544965,
  4.0277599340967605, 1.5311440225923072, 1.9268975857252753, 1.5710085786189376,
  0.1419741423159666, 0.08095585699070525, 0.11113016807439086, 6.574814013956317,
  3.682060918558413, 0.29740186079681685, 0.9478834410919608, 237.646969566143,
  1.6013822749149331, 1.6404015106222904, 1.8658477474985846, 5.858704555239803,
  0.0774542642692999, 0.13978299990609025, 1.5738433916819508,
];

const WEIGHTS = [
  0.020592677627290147, 0.3372807050971367, 0.43114287972578974,
  -0.06575894589066014, -0.15576811623151993, 0.272415486509639,
  -0.023013895961212706, 0.38496972629422965, 0.10946719703412695,
  0.6256779385154556, -0.31594285251634285, -0.5151470898764129,
  0.0027885821279844103, -0.7729641916366146, 0.5532016741992998,
  -0.28098495857440065, -0.22104021014953779, -0.32649437073136556,
  0.5421400357663533, 0.09260948515616155, -0.16459226355227194,
  -0.38653631984806097, -0.0033699786714514453,
];

const INTERCEPT = -5.213590656881463;
const COLD_WEEK_SLOPE = -0.015;
const BREAKOUT_TARGET = 100000;
const ELIGIBLE_BELOW = 25000;
const MAX_PICKS = 10;

// ---------------------------------------------------------------------------
// Small numeric helpers.
// ---------------------------------------------------------------------------

function median(values: number[]): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 1
    ? sorted[mid]
    : (sorted[mid - 1] + sorted[mid]) / 2;
}

// Ordinary-least-squares slope of y against x (both same length).
function slope(xs: number[], ys: number[]): number {
  if (xs.length < 2) return 0;
  const mx = xs.reduce((a, b) => a + b, 0) / xs.length;
  const my = ys.reduce((a, b) => a + b, 0) / ys.length;
  let num = 0;
  let den = 0;
  for (let i = 0; i < xs.length; i++) {
    num += (xs[i] - mx) * (ys[i] - my);
    den += (xs[i] - mx) * (xs[i] - mx);
  }
  return den === 0 ? 0 : num / den;
}

function log1p(x: number): number {
  return Math.log1p(x);
}

// ---------------------------------------------------------------------------
// Per-game features. `days` is the 14 daily counts, oldest first.
// Slopes are log-linear fits over the non-zero days only (a launch day's dip
// is noise, not decline), and are zeroed when too few points exist.
// ---------------------------------------------------------------------------

interface Game {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
}

interface Scored {
  id: string;
  probability: number;
}

function describe(game: Game): { features: number[]; slopeAll: number; slopeWeek: number } {
  const raw = game.daily_visits.slice();
  while (raw.length < 14) raw.unshift(0);
  const days = raw.slice(-14);

  const activeIdx: number[] = [];
  for (let i = 0; i < days.length; i++) if (days[i] > 0) activeIdx.push(i);
  const active = activeIdx.map((i) => days[i]);
  const logDays = days.map((v) => log1p(v));

  // Growth slopes over active days only.
  const slopeAll =
    activeIdx.length >= 4
      ? slope(activeIdx, activeIdx.map((i) => logDays[i]))
      : 0;
  const lateIdx = activeIdx.filter((i) => i >= 7);
  const slopeWeek =
    lateIdx.length >= 3
      ? slope(lateIdx, lateIdx.map((i) => logDays[i]))
      : 0;

  // Sustained level: the median of the last three days, or, for a launch
  // with gaps in those days, the mean of its active days.
  const lastThree = days.slice(-3);
  const sustained =
    lastThree.every((v) => v > 0)
      ? median(lastThree)
      : active.length > 0
        ? active.reduce((a, b) => a + b, 0) / active.length
        : 0;

  const medWeek = median(days.slice(7));
  const medFirst = median(days.slice(0, 7));
  const last = days[days.length - 1];
  const medActive = active.length > 0 ? median(active) : 0;

  // Spikes are measured against the median of active days only: for a new
  // game most days are zero, so a spike over all 14 days would explode and
  // bury a launch that is actually breaking out.
  const spike = medActive > 0 ? Math.max(...days) / medActive : 0;
  const spikeLast = medActive > 0 ? last / medActive : 0;
  const hugeSpike = spike > 7 ? 1 : 0;

  // Growth from the first active day to the last one.
  const activeGrowth =
    active.length >= 2 ? Math.log(active[active.length - 1] / active[0]) : 0;

  const trend =
    medFirst > 0 ? medWeek / medFirst : medWeek === 0 ? 1 : medWeek;

  const need = log1p(Math.max(BREAKOUT_TARGET - game.visits, 0) / Math.max(sustained, 1));
  const needLast = log1p(Math.max(BREAKOUT_TARGET - game.visits, 0) / Math.max(last, 1));

  // Exponential 30-day projection from the recent weekly slope, clipped so
  // a four-point launch slope cannot project absurd totals.
  const s = Math.max(-0.2, Math.min(0.2, slopeWeek));
  const projected =
    Math.abs(s) < 1e-9
      ? game.visits + 30 * sustained
      : game.visits + (sustained * (Math.exp(30 * s) - 1)) / s;

  const features = [
    log1p(game.visits),
    game.favorites / Math.max(game.visits, 1),
    log1p(game.avg_session_min),
    log1p(game.days_since_release),
    active.length,
    log1p(sustained),
    log1p(medWeek),
    log1p(last),
    slopeWeek,
    slopeAll,
    slopeWeek - slopeAll,
    spike,
    spikeLast,
    hugeSpike,
    activeGrowth,
    trend,
    need,
    needLast,
    log1p(Math.max(projected, 0)),
    Math.max(projected, 0) / BREAKOUT_TARGET,
    0, // filled below: slopeAll relative to the week's median
    0, // filled below: slopeWeek relative to the week's median
    log1p(lastThree.reduce((a, b) => a + b, 0)),
  ];
  return { features, slopeAll, slopeWeek };
}

function breakoutProbability(features: number[]): number {
  let z = INTERCEPT;
  for (let j = 0; j < WEIGHTS.length; j++) {
    z += WEIGHTS[j] * ((features[j] - MEANS[j]) / SCALES[j]);
  }
  if (z > 30) return 1;
  if (z < -30) return 0;
  return 1 / (1 + Math.exp(-z));
}

// ---------------------------------------------------------------------------
// Ranking.
// ---------------------------------------------------------------------------

function rank(snapshot: { games: Game[] }): string[] {
  const games = snapshot.games ?? [];
  const described = games.map((g) => describe(g));
  const weekSlope = median(described.map((d) => d.slopeAll));

  // A cold week: the platform is drifting down, nothing is expected to
  // break out, and any pick scores 0 — so pick nothing.
  if (weekSlope < COLD_WEEK_SLOPE) return [];

  const scored: Scored[] = [];
  for (let i = 0; i < games.length; i++) {
    if (games[i].visits >= ELIGIBLE_BELOW) continue;
    const f = described[i].features;
    f[20] = described[i].slopeAll - weekSlope;
    f[21] = described[i].slopeWeek - median(described.map((d) => d.slopeWeek));
    scored.push({ id: games[i].id, probability: breakoutProbability(f) });
  }

  const expected = scored.reduce((a, s) => a + s.probability, 0);
  const k = Math.max(0, Math.min(MAX_PICKS, Math.round(expected)));
  scored.sort((a, b) =>
    b.probability !== a.probability
      ? b.probability - a.probability
      : b.id < a.id
        ? -1
        : b.id > a.id
          ? 1
          : 0,
  );
  return scored.slice(0, k).map((s) => s.id);
}

// ---------------------------------------------------------------------------
// Entry point: read /input/<id>.in, write /output/<id>.out.
// argv[2]/argv[3] override the paths when given (local testing).
// ---------------------------------------------------------------------------

function findInput(): { path: string; id: string } {
  const fromArg = process.argv[2];
  if (fromArg) {
    const id = basename(fromArg).replace(/\.in$/, "");
    return { path: fromArg, id };
  }
  const dir = process.env.MAKEFUN_INPUT_DIR ?? "/input";
  const names = readdirSync(dir)
    .filter((n) => n.endsWith(".in"))
    .sort();
  if (names.length === 0) throw new Error(`no .in file in ${dir}`);
  return { path: join(dir, names[0]), id: names[0].replace(/\.in$/, "") };
}

function main(): void {
  const { path, id } = findInput();
  const snapshot = JSON.parse(readFileSync(path, "utf8"));
  const ranked = rank(snapshot);
  const outPath =
    process.argv[3] ??
    join(process.env.MAKEFUN_OUTPUT_DIR ?? "/output", `${id}.out`);
  const outDir = outPath.slice(0, outPath.lastIndexOf("/"));
  if (outDir && !existsSync(outDir)) mkdirSync(outDir, { recursive: true });
  writeFileSync(outPath, JSON.stringify({ ranked }) + "\n", "utf8");
}

main();
