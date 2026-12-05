// Undervisited Radar — logistic breakout ranker (model4).
//
// Reads one snapshot {"snapshot_date", "games": [...]}, scores every
// eligible game (visits < 25,000) with a 23-feature logistic regression
// fitted on the 12 practice snapshots, and writes the top-ranked ids as
// {"ranked": [...]}. Standard library only, fully deterministic.
//
// Usage (grader):  node main.ts
//   input : the single *.in file in /input (or $MAKEFUN_INPUT_DIR)
//   output: $MAKEFUN_OUTPUT_DIR/<id>.out (or /output/<id>.out)
// Local:    node main.ts [inputPath] [outputPath]

import * as fs from "node:fs";
import * as path from "node:path";

// ---------------------------------------------------------------------------
// Fitted model constants (logistic regression, full-batch GD, lr 0.5,
// 600 iterations, L2 lam 0.5 on weights, trained on all eligible games
// from practice snapshots p01..p12; features standardised with mu/sd).
// ---------------------------------------------------------------------------

const W0 = -5.093538764302279;

// Feature weights, in feature order (see features() below).
const W: number[] = [
  0.056133257754436644, 0.4335661213131778, 0.25482780927923426,
  -0.3341485420062984, -0.43475268879954404, 0.30995976562821564,
  0.015002884101462251, 0.5054384913389993, 0.10632717440839903,
  0.8192241109895823, 0.24502529855723817, 0.08496571471040197,
  0.24194345610979556, 0.12233849751141189, -1.0556152676154256,
  0.2633222868647597, -0.4790201257637789, -0.2695430655903688,
  0.17034287230171014, 0.7084450763215286, -0.1649305805423675,
  -0.15951065612360604, -0.423551590113468,
];

// Training means of the 23 features.
const MU: number[] = [
  8.06029058782559, 0.052467210006016916, 13.898709677419369,
  3.5727746340272803, 11.931612903225806, 4.701899618024164,
  4.084460925793641, 4.727516067341359, 0.01559417031287597,
  0.015490325723696982, 0.6429809176416665, 12.493933346918631,
  109.0884516956702, 1.6207305315253617, 0.24301075268817204,
  0.19190933380787503, 101.64509376650781, 3.3746175111175827,
  8.046106020977046, 9.42344813557976, 0.5638722300166166,
  0.014457708718890943, 0.014561553308069927,
];

// Training standard deviations of the 23 features.
const SD: number[] = [
  1.3149902108839395, 0.02984697592663667, 7.748135708201991,
  1.5817431165028097, 4.027759935096761, 1.5330633050472287,
  1.9268975867252753, 1.5710085796189377, 0.15212091615647644,
  0.08193155431717894, 1.8817891251436578, 102.23704730588436,
  364.18160600084406, 2.090330182235792, 0.42890153604749465,
  0.8208057801468376, 315.5988621711532, 1.606740752944473,
  0.07145261340474465, 1.5841520544404641, 1.9486202137544082,
  0.07805865693305807, 0.14967929911604488,
];

// ---------------------------------------------------------------------------
// Small numeric helpers.
// ---------------------------------------------------------------------------

function median(values: number[]): number {
  if (values.length === 0) return 0;
  const s = [...values].sort((a, b) => a - b);
  const n = s.length;
  return n % 2 === 1 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2;
}

function mean(values: number[]): number {
  if (values.length === 0) return 0;
  let total = 0;
  for (const v of values) total += v;
  return total / values.length;
}

// OLS slope of ln(value) vs day index over (index, value) pairs.
// Returns 0 when fewer than two pairs or the denominator is 0.
function logSlope(pairs: Array<[number, number]>): number {
  if (pairs.length < 2) return 0;
  const n = pairs.length;
  let sx = 0;
  let sy = 0;
  let sxx = 0;
  let sxy = 0;
  for (const [i, v] of pairs) {
    const y = Math.log(v);
    sx += i;
    sy += y;
    sxx += i * i;
    sxy += i * y;
  }
  const den = n * sxx - sx * sx;
  return den === 0 ? 0 : (n * sxy - sx * sy) / den;
}

// ---------------------------------------------------------------------------
// Features. d = daily_visits[0..13] oldest -> newest, v = visits,
// f = favorites, s = avg_session_min, a = days_since_release.
// Returns the 23 features in the order the weights expect.
// ---------------------------------------------------------------------------

interface Game {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
}

function features(g: Game, medSlope: number): number[] {
  const d = g.daily_visits;
  const v = g.visits;

  // Non-zero days and their values.
  const nz: Array<[number, number]> = [];
  for (let i = 0; i < d.length; i++) {
    if (d[i] > 0) nz.push([i, d[i]]);
  }
  const nzVals = nz.map(([, x]) => x);
  const nzCount = nz.length;

  const last3 = d.slice(11, 14);
  const prev3 = d.slice(8, 11);
  const last7 = d.slice(7, 14);
  const sus3 = median(last3); // sustained level, last 3 days
  const susPrev = median(prev3); // sustained level, previous 3 days
  // Current level: sustained recent level, or mean of non-zero days
  // for games too new to have 7 non-zero days.
  const level = nzCount >= 7 ? sus3 : mean(nzVals);

  // Log-growth slopes (recent week, and whole history).
  const slope7 = logSlope(nz.filter(([i]) => i >= 7));
  const slopeAll = nzCount >= 4 ? logSlope(nz) : 0;

  // Spike measures: how far the peak sits above the typical day.
  const spikeAll = Math.max(...d) / Math.max(1, median(d));

  // Mechanistic need: daily rate required to reach 100k in 30 days.
  const need = (100000 - v) / 30;

  // Projected total: level growing at slope7 for 30 days, with the
  // excess growth decaying 5% per day.
  const gfac = Math.exp(Math.min(0.25, Math.max(0, slope7)));
  let proj = v;
  let r = level;
  for (let t = 0; t < 30; t++) {
    r *= 1 + (gfac - 1) * Math.pow(0.95, t);
    proj += r;
  }

  let growthNz = 0;
  if (nzCount >= 4) {
    growthNz =
      Math.log(mean(nzVals.slice(-3)) + 1) - Math.log(mean(nzVals.slice(0, 3)) + 1);
  }

  return [
    Math.log(v + 1), // ln(visits+1)
    g.favorites / Math.max(1, v), // favorites rate
    g.avg_session_min, // avg session length
    Math.log(g.days_since_release), // ln(age)
    nzCount, // number of non-zero days
    Math.log(level + 1), // ln(current level+1)
    Math.log(median(last7) + 1), // ln(median last 7d+1)
    Math.log(d[13] + 1), // ln(last day+1)
    slope7, // log-slope, last 7 days
    slopeAll, // log-slope, all non-zero days
    Math.log(sus3 + 1) - Math.log(susPrev + 1), // acceleration
    Math.max(...last3) / Math.max(1, sus3), // spike, last 3 days
    spikeAll, // spike, whole history
    Math.log(spikeAll), // ln(spike)
    spikeAll > 10 ? 1 : 0, // huge-spike flag
    growthNz, // growth from first to last non-zero days
    sus3 / Math.max(1, median(d.slice(0, 7))), // trend ratio vs first week
    Math.log(need / Math.max(1, level)), // ln(need / level)
    Math.log(need + 1), // ln(need+1)
    Math.log(proj + 1), // ln(projected total+1)
    proj / 100000, // projected total as fraction of 100k
    slopeAll - medSlope, // slope_all relative to snapshot median
    slope7 - medSlope, // slope7 relative to snapshot median
  ];
}

// Logistic probability from the 23 standardised features.
function breakoutProb(feat: number[]): number {
  let z = W0;
  for (let i = 0; i < feat.length; i++) {
    z += W[i] * ((feat[i] - MU[i]) / SD[i]);
  }
  const clipped = Math.max(-30, Math.min(30, z));
  return 1 / (1 + Math.exp(-clipped));
}

// ---------------------------------------------------------------------------
// Ranking.
// ---------------------------------------------------------------------------

// Median log-slope across ALL games in the snapshot (eligible and not):
// the snapshot's overall growth climate, used by the week rule below.
function snapshotMedSlope(games: Game[]): number {
  const slopes: number[] = [];
  for (const g of games) {
    const pairs: Array<[number, number]> = [];
    for (let i = 0; i < g.daily_visits.length; i++) {
      if (g.daily_visits[i] > 0) pairs.push([i, g.daily_visits[i]]);
    }
    slopes.push(pairs.length >= 2 ? logSlope(pairs) : 0);
  }
  return median(slopes);
}

function rankGames(games: Game[]): string[] {
  const medSlope = snapshotMedSlope(games);

  // Week rule: in a cold week (median slope deeply negative) no game is
  // likely to break out, so output an empty list rather than noise.
  if (medSlope < -0.015) return [];

  // Score eligible games only.
  const scored: Array<{ id: string; p: number }> = [];
  for (const g of games) {
    if (g.visits >= 25000) continue;
    scored.push({ id: g.id, p: breakoutProb(features(g, medSlope)) });
  }
  // Highest probability first; id breaks ties so the order is stable.
  scored.sort((a, b) => (b.p !== a.p ? b.p - a.p : a.id < b.id ? -1 : 1));

  // List length follows the week's climate: hotter weeks get more picks.
  const k = medSlope > 0.02 ? 10 : medSlope > -0.005 ? 8 : 5;
  return scored.slice(0, k).map((s) => s.id);
}

// ---------------------------------------------------------------------------
// I/O: input is the single *.in file in /input (or $MAKEFUN_INPUT_DIR);
// answer goes to $MAKEFUN_OUTPUT_DIR/<id>.out (or /output/<id>.out).
// Optional argv: node main.ts [inputPath] [outputPath].
// ---------------------------------------------------------------------------

function main(): void {
  let inputPath: string;
  let outputPath: string;

  if (process.argv[2]) {
    inputPath = process.argv[2];
    const id = path.basename(inputPath, ".in");
    outputPath =
      process.argv[3] ??
      path.join(process.env.MAKEFUN_OUTPUT_DIR ?? "/output", `${id}.out`);
  } else {
    const inputDir = process.env.MAKEFUN_INPUT_DIR ?? "/input";
    const inputs = fs
      .readdirSync(inputDir)
      .filter((f) => f.endsWith(".in"))
      .sort();
    if (inputs.length === 0) {
      throw new Error(`no .in file found in ${inputDir}`);
    }
    inputPath = path.join(inputDir, inputs[0]);
    const id = path.basename(inputs[0], ".in");
    outputPath = path.join(
      process.env.MAKEFUN_OUTPUT_DIR ?? "/output",
      `${id}.out`,
    );
  }

  const snap = JSON.parse(fs.readFileSync(inputPath, "utf8")) as {
    games: Game[];
  };
  const ranked = rankGames(snap.games);

  fs.mkdirSync(path.dirname(outputPath), { recursive: true });
  fs.writeFileSync(outputPath, JSON.stringify({ ranked }) + "\n", "utf8");
}

main();

