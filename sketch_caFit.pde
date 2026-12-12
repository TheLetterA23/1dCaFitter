// CA image fitter
//
// Evolves a 1D multi-state cellular automaton (rule table + starting row)
// so that its space-time diagram looks like a low-res target picture.
// Row 0 of the simulation is the starting row, every row below is one more
// generation.
//
// Overhang: the simulation is wider and taller than the picture. Extra
// columns on both sides and extra generations at the top are simulated but
// not scored, so the CA can grow supporting structure there (and settle
// out of its starting row) before the scored area begins. Only the box
// outlined in the CA panels is compared with the target. The starting row
// spans the full simulated width, and the wrap-around happens at the outer
// edge of the overhang.
//
// Search: several independent "climbers" run in parallel threads. Each one
// keeps mutating its rule and starting row, and keeps a mutation when the
// picture matches the target at least as well (hill climbing with neutral
// drift). A climber that has not improved for a while is "kicked": it
// restarts from its best with several random mutations. Every few seconds
// the worst climber is replaced by a kicked copy of the overall best.
// Annealing (A) optionally accepts some worse mutations too.
//
// Colors: each state gets a color fitted automatically to the target, so
// the search only has to get the structure right.
//
// Score: mostly a blurred comparison (the image is cut into BLUR x BLUR
// blocks and each block's average color is compared). The state colors are
// solved by least squares from the mix of states in each block, so the CA
// can make in-between colors by dithering, like a halftone. A smaller
// per-pixel term keeps sharp edges in place. Set BLUR to 1 with the B key
// for a strict per-pixel match.
//
// Target: data/target.png (or .jpg) if present, otherwise a generated
// test picture. Press O to pick any image file.
//
// Controls:
//   O      Open a target image
//   R      Restart with new random rules and starting rows
//   SPACE  Pause / resume the search
//   +  -   More / fewer states (2..10), keeps as much of the rules as fits
//   [  ]   Narrower / wider working resolution (restarts)
//   B      Cycle blur block size (1, 2, 3, 4, 6, 8)
//   X      Cycle side overhang (0, 5, 10, 20, 40 cells on each side)
//   Y      Cycle top overhang (0, 10, 20, 40, 80 generations)
//   L      Starting row: evolved (random at first) / fixed single cell.
//          With single cell on, the row is all state 0 with one state-1
//          cell in the middle, and only the rule is mutated.
//   K     Kick all climbers (the best found is kept)
//   A      Annealing on / off (sometimes accepts worse candidates)
//   V      Large view: fitted colors / blurred (what the score sees) / raw states
//          (all of them are always shown small on the left, next to the target)
//   ,  .   Mutate the starting row more / the rule more
//   P      Print rule number (same encoding as sketch_1dCa) and start row
//   S      Save a screenshot and a text file with the rule and start row
//
// Rule encoding (same as sketch_1dCa):
//   The neighborhood (left, center, right) maps to the table entry at
//   index = left*N^2 + center*N + right. Read as a base-N number with
//   entry 0 least significant, the table is the rule number.

import java.math.BigInteger;

// ---------------- settings ----------------

int targetW = 80;          // working width in cells ([ and ] change it)
int maxH = 200;            // cap on working height
int states = 4;            // number of cell states
final int MAX_STATES = 500;
float pRule = 0.6;         // chance a mutation changes the rule (else the start row)
int budgetMs = 25;         // search time per frame

int[] BLUR_SIZES = { 1, 2, 3, 4, 6, 8 };
int blurIndex = 3;         // block size BLUR_SIZES[blurIndex] (B cycles)
double pixWeight = 0.25;   // weight of the per-pixel term next to the blurred term

// Unscored overhang around the picture (X and Y cycle these)
int[] SIDE_PADS = { 0, 5, 10, 20, 40 };
int[] TOP_PADS = { 0, 10, 20, 40, 80, 100, 120 };
int sideIndex = 2;         // cells on each side: SIDE_PADS[sideIndex]
int topIndex = 2;          // generations above: TOP_PADS[topIndex]
int padSide, padTop;
int simW, simH;            // simulated size: W + 2*padSide by padTop + H

long kickAfter = 150000;   // evaluations without improvement before a climber is kicked
int migrateEvery = 150;    // frames between replacing the worst climber with the best

// Escalating mutations: every stagnateEvals evaluations (all climbers
// together) without a new overall best raise the boost level by one, up to
// MAX_BOOST. Higher levels make big mutations (4+ rule entries at once,
// longer start-row runs, bigger kicks) more likely and bigger. A new best
// resets the level to 0.
long stagnateEvals = 2000000;
final int MAX_BOOST = 6;
volatile int boost = 0;    // current level, read by the climber threads
long lastBestEval = 0;     // totalEvals() when the overall best last improved

// Climber threads: one per core, leaving one free for drawing
int nClimbers = constrain(Runtime.getRuntime().availableProcessors() - 1, 1, 12);

// ---------------- target ----------------

PImage source;             // full-size target picture
PImage targetImg;          // resized to W x H
int W, H;                  // working size (cells x generations)
int[] tr, tg, tb;          // target channels, one entry per pixel
double pixTT;              // sum of r^2 + g^2 + b^2 over the target pixels
volatile String pendingPath = null;  // set by the file dialog thread

// Blocks for the blurred comparison
int blur;
int bw, bh, nBlocks;
int[] blockOf;             // block index of each pixel
int[] bN;                  // pixels per block
double[] bTr, bTg, bTb;    // mean target color per block
double blockTT;            // sum over blocks of n * |mean|^2

// ---------------- search ----------------

Climber[] climbers;
java.util.concurrent.ExecutorService pool;

int[] bestRule, bestStart; // best found by any climber
double bestErr;

Evaluator viewer = new Evaluator();  // scratch for drawing the best
PImage[] views = new PImage[3];      // renderings of the best: fitted, blurred, raw
boolean bestDirty = true;
color[] huePalette;
double bestPixErr, bestBlockErr;

boolean paused = false;
boolean anneal = true;
boolean singleSeed = true;  // L: start from one cell instead of an evolved random row
int viewMode = 0;          // 0 fitted, 1 blurred, 2 raw
String[] VIEW_NAMES = { "fitted colors", "blurred, as scored", "raw states" };
final double T0 = 5.0;           // starting temperature (in per-channel MSE units)
final double T_DECAY = 0.999999; // per evaluation

float evalsPerSec = 0;
long evalsAtMark = 0;
int markMs = 0;

FloatList history = new FloatList();  // best score (as RMSE) over time
final int HISTORY_MAX = 600;

// ---------------- layout ----------------

final int BOX = 570;
final int LEFT_X = 20, RIGHT_X = 610, TOP_Y = 40;
final int GRID_GAP = 10;   // gap between the small panels on the left

void setup() {
  size(1200, 840);
  noSmooth(); // keep cells sharp when scaled up
  textSize(14);

  // Daemon threads, so the pool never keeps the sketch alive
  pool = java.util.concurrent.Executors.newFixedThreadPool(nClimbers,
    new java.util.concurrent.ThreadFactory() {
      public Thread newThread(Runnable r) {
        Thread t = new Thread(r, "climber");
        t.setDaemon(true);
        return t;
      }
    });

  climbers = new Climber[nClimbers];
  for (int i = 0; i < nClimbers; i++) climbers[i] = new Climber();

  println(nClimbers + " climber threads");

  source = loadStartImage();
  restart();
}

void draw() {

  // An image picked in the file dialog is applied here, on the draw thread
  if (pendingPath != null) {
    String path = pendingPath;
    pendingPath = null;
    PImage img = loadImage(path);
    if (img != null && img.width > 0 && img.height > 0) {
      source = img;
      restart();
    } else {
      println("Could not load " + path);
    }
  }

  if (!paused) {
    search();
    collectBest();
    updateBoost();
    if (frameCount % migrateEvery == 0) migrate();
  }

  if (bestDirty) {
    renderBest();
    bestDirty = false;
  }

  if (frameCount % 10 == 0) {
    history.append((float) scoreRmse(bestErr));
    if (history.size() > HISTORY_MAX) history.remove(0);
  }

  int now = millis();
  if (now - markMs >= 1000) {
    long e = totalEvals();
    evalsPerSec = (e - evalsAtMark) * 1000.0 / (now - markMs);
    evalsAtMark = e;
    markMs = now;
  }

  background(25);
  fill(220);
  text("Target and all views  (" + W + " x " + H + " scored)", LEFT_X, TOP_Y - 12);
  text("Best CA  (" + VIEW_NAMES[viewMode] + ", V to switch)", RIGHT_X, TOP_Y - 12);

  // Left: 2 x 2 grid of target and every view mode
  int small = (BOX - GRID_GAP) / 2;
  int ss = panelScale(small);
  int x2 = LEFT_X + small + GRID_GAP, y2 = TOP_Y + small + GRID_GAP;
  drawTargetPanel(LEFT_X, TOP_Y, small, ss);
  drawSimPanel(views[0], x2, TOP_Y, small, ss);
  drawSimPanel(views[1], LEFT_X, y2, small, ss);
  drawSimPanel(views[2], x2, y2, small, ss);
  panelLabel("target", LEFT_X, TOP_Y);
  panelLabel(VIEW_NAMES[0], x2, TOP_Y);
  panelLabel(VIEW_NAMES[1], LEFT_X, y2);
  panelLabel(VIEW_NAMES[2], x2, y2);

  // Right: the selected view, large
  drawSimPanel(views[viewMode], RIGHT_X, TOP_Y, BOX, panelScale(BOX));
  drawInfo();
  drawHistory(RIGHT_X, TOP_Y + BOX + 30, BOX, 170);
}

// ================= search =================

// Run every climber in parallel for budgetMs, then wait for all of them.
// Settings only change between frames, so the climbers can read the
// target and settings without locking.
void search() {

  final long deadline = System.nanoTime() + budgetMs * 1000000L;

  java.util.List<java.util.concurrent.Callable<Object>> tasks =
    new java.util.ArrayList<java.util.concurrent.Callable<Object>>();

  for (final Climber c : climbers) {
    tasks.add(java.util.concurrent.Executors.callable(new Runnable() {
      public void run() {
        c.runUntil(deadline);
      }
    }));
  }

  try {
    for (java.util.concurrent.Future<Object> f : pool.invokeAll(tasks)) {
      try {
        f.get();
      } catch (java.util.concurrent.ExecutionException ex) {
        ex.getCause().printStackTrace();
      }
    }
  } catch (InterruptedException ex) {
    Thread.currentThread().interrupt();
  }
}

// Copy the best climber's best into the global best
void collectBest() {

  for (Climber c : climbers) {
    if (c.bestErr < bestErr) {
      bestRule = c.bestRule.clone();
      bestStart = c.bestStart.clone();
      bestErr = c.bestErr;
      bestDirty = true;
      lastBestEval = totalEvals();
      boost = 0;
    }
  }
}

// Raise the mutation boost the longer the overall best stays unchanged
void updateBoost() {
  long stuck = totalEvals() - lastBestEval;
  boost = (int) Math.min(MAX_BOOST, stuck / stagnateEvals);
}

// Replace the worst climber with a kicked copy of the global best
void migrate() {

  if (climbers.length < 2) return;

  Climber worst = climbers[0];
  for (Climber c : climbers) {
    if (c.bestErr > worst.bestErr) worst = c;
  }
  if (worst.bestErr <= bestErr) return; // all are as good as the best

  worst.adopt(bestRule, bestStart);
  worst.kick();
}

long totalEvals() {
  long e = 0;
  for (Climber c : climbers) e += c.evals;
  return e;
}

// ================= simulation and fitness =================

// Scratch buffers and scoring. Each climber has its own, so they can
// run in parallel.
class Evaluator {

  int[] grid;              // space-time diagram, simW x simH (overhang included)
  int[] bCnt;             // per block, per state: pixel count
  long[] cnt = new long[MAX_STATES];
  long[] sR = new long[MAX_STATES];
  long[] sG = new long[MAX_STATES];
  long[] sB = new long[MAX_STATES];
  double[] G = new double[MAX_STATES * MAX_STATES];  // normal equations
  double[] Rm = new double[MAX_STATES * 3];
  double[] X = new double[MAX_STATES * 3];           // fitted palette (r,g,b per state)
  double[] L = new double[MAX_STATES * MAX_STATES];  // Cholesky factor
  int[] present = new int[MAX_STATES];
  double lastPixErr, lastBlockErr;

  // Row 0 = start, then simH-1 generations, simW wide, with wrap-around
  // edges (same rolling neighborhood loop as step() in sketch_1dCa)
  void simulate(int[] rule, int[] start) {

    int n = states;
    int s2 = n * n;
    int[] g = grid;
    int sw = simW;

    System.arraycopy(start, 0, g, 0, sw);

    for (int y = 1; y < simH; y++) {

      int prev = (y - 1) * sw;
      int cur = y * sw;

      int left = g[prev + sw - 1];
      int center = g[prev];

      for (int i = 0; i < sw; i++) {
        int right = g[prev + (i + 1 < sw ? i + 1 : 0)];
        g[cur + i] = rule[left * s2 + center * n + right];
        left = center;
        center = right;
      }
    }
  }

  // Simulate and score. Lower is better. Also leaves the fitted palette in X.
  // Only the W x H area inside the overhang is scored.
  //
  // Per-pixel term: each state drawn in the mean target color of its pixels
  // (the best palette for a pixel match):  sum|t|^2 - sum_k |S_k|^2 / n_k
  //
  // Blurred term: per block, the CA's color is sum_k f_k * c_k where f_k is
  // the fraction of the block in state k. The palette c minimizing the
  // block error is the least-squares solution of G c = R with
  //   G[k][j] = sum_b cnt_bk * cnt_bj / n_b,   R[k] = sum_b cnt_bk * T_b
  // and then the error is  sum_b n_b |T_b|^2 - R . c
  double evaluate(int[] rule, int[] start) {

    if (grid == null || grid.length != simW * simH) grid = new int[simW * simH];
    if (bCnt == null || bCnt.length != nBlocks * MAX_STATES) bCnt = new int[nBlocks * MAX_STATES];

    simulate(rule, start);

    int S = states;
    int[] g = grid;

    for (int k = 0; k < S; k++) {
      cnt[k] = 0; sR[k] = 0; sG[k] = 0; sB[k] = 0;
    }
    java.util.Arrays.fill(bCnt, 0, nBlocks * S, 0);

    for (int y = 0; y < H; y++) {
      int gRow = (padTop + y) * simW + padSide;  // scored row in the grid
      int tRow = y * W;                          // same row in the target
      for (int x = 0; x < W; x++) {
        int k = g[gRow + x];
        int p = tRow + x;
        cnt[k]++;
        sR[k] += tr[p];
        sG[k] += tg[p];
        sB[k] += tb[p];
        bCnt[blockOf[p] * S + k]++;
      }
    }

    // Per-pixel term
    double pe = pixTT;
    for (int k = 0; k < S; k++) {
      if (cnt[k] > 0) {
        double r = sR[k], gg = sG[k], b = sB[k];
        pe -= (r * r + gg * gg + b * b) / cnt[k];
      }
    }
    lastPixErr = Math.max(pe, 0);

    // Blurred term: build normal equations, touching only states present
    java.util.Arrays.fill(G, 0, S * S, 0);
    java.util.Arrays.fill(Rm, 0, S * 3, 0);

    for (int b = 0; b < nBlocks; b++) {

      int base = b * S;
      int np = 0;
      for (int k = 0; k < S; k++) {
        if (bCnt[base + k] > 0) present[np++] = k;
      }

      double inv = 1.0 / bN[b];
      double r = bTr[b], gg = bTg[b], bb = bTb[b];

      for (int a = 0; a < np; a++) {
        int k = present[a];
        double ck = bCnt[base + k];
        Rm[k * 3] += ck * r;
        Rm[k * 3 + 1] += ck * gg;
        Rm[k * 3 + 2] += ck * bb;
        double cki = ck * inv;
        for (int c = a; c < np; c++) {
          int j = present[c];
          G[k * S + j] += cki * bCnt[base + j];
        }
      }
    }

    // Mirror the upper triangle, add a tiny ridge so unused states solve to 0
    for (int k = 0; k < S; k++) {
      for (int j = 0; j < k; j++) {
        G[k * S + j] = G[j * S + k];
      }
      G[k * S + k] += 1e-3;
    }

    solvePalette(S);

    double be = blockTT;
    for (int i = 0; i < S * 3; i++) be -= Rm[i] * X[i];
    lastBlockErr = Math.max(be, 0);

    return lastBlockErr + pixWeight * lastPixErr;
  }

  // Solve G X = Rm (3 right-hand sides) by Cholesky, G is S x S
  void solvePalette(int S) {

    for (int i = 0; i < S; i++) {
      for (int j = 0; j <= i; j++) {
        double sum = G[i * S + j];
        for (int k = 0; k < j; k++) sum -= L[i * S + k] * L[j * S + k];
        if (i == j) {
          L[i * S + i] = Math.sqrt(Math.max(sum, 1e-12));
        } else {
          L[i * S + j] = sum / L[j * S + j];
        }
      }
    }

    for (int c = 0; c < 3; c++) {
      // Forward: L y = r
      for (int i = 0; i < S; i++) {
        double sum = Rm[i * 3 + c];
        for (int k = 0; k < i; k++) sum -= L[i * S + k] * X[k * 3 + c];
        X[i * 3 + c] = sum / L[i * S + i];
      }
      // Back: L^T x = y
      for (int i = S - 1; i >= 0; i--) {
        double sum = X[i * 3 + c];
        for (int k = i + 1; k < S; k++) sum -= L[k * S + i] * X[k * 3 + c];
        X[i * 3 + c] = sum / L[i * S + i];
      }
    }
  }
}

// One independent hill climber with its own random generator
class Climber extends Evaluator {

  int[] rule, start;           // current point
  double err;
  int[] candRule, candStart;   // candidate being tested
  int[] bestRule, bestStart;   // this climber's best
  double bestErr;
  double temp = T0;

  long evals = 0;
  long accepted = 0;
  long lastImprove = 0;
  int improvements = 0;
  int kicks = 0;

  java.util.Random rng = new java.util.Random();

  int rnd(int n) {
    return rng.nextInt(n);
  }

  // Random rule and starting row for the current settings
  void randomize() {

    bestRule = new int[states * states * states];
    for (int i = 0; i < bestRule.length; i++) bestRule[i] = rnd(states);

    if (singleSeed) {
      bestStart = seedRow();
    } else {
      bestStart = new int[simW];
      for (int i = 0; i < simW; i++) bestStart[i] = rnd(states);
    }

    evals = 0;
    accepted = 0;
    improvements = 0;
    kicks = 0;

    restartFromBest();
  }

  // Take over a given rule and starting row as best and current
  void adopt(int[] r, int[] s) {
    bestRule = r.clone();
    bestStart = s.clone();
    restartFromBest();
  }

  // Current = best, re-scored (also after settings changed)
  void restartFromBest() {

    rule = bestRule.clone();
    start = bestStart.clone();
    candRule = new int[rule.length];
    candStart = new int[start.length];

    err = evaluate(rule, start);
    bestErr = err;
    temp = T0;
    lastImprove = evals;
  }

  void runUntil(long deadline) {

    do {
      for (int rep = 0; rep < 20; rep++) {

        System.arraycopy(rule, 0, candRule, 0, rule.length);
        System.arraycopy(start, 0, candStart, 0, start.length);
        mutate(candRule, candStart);

        double e = evaluate(candRule, candStart);
        evals++;

        boolean accept = e <= err;
        if (!accept && anneal && temp > 1e-6) {
          double delta = (e - err) / (W * H * 3.0); // per-channel MSE units
          accept = rng.nextDouble() < Math.exp(-delta / temp);
        }
        if (anneal) temp = Math.max(temp * T_DECAY, 1e-4);

        if (accept) {
          // Swap candidate into current (the old current becomes scratch)
          int[] t = rule; rule = candRule; candRule = t;
          t = start; start = candStart; candStart = t;
          err = e;
          accepted++;

          if (e < bestErr) {
            System.arraycopy(rule, 0, bestRule, 0, rule.length);
            System.arraycopy(start, 0, bestStart, 0, start.length);
            bestErr = e;
            improvements++;
            lastImprove = evals;
          }
        }
      }

      // Stuck for a long time: shake up the current point
      if (!anneal && evals - lastImprove > kickAfter) kick();

    } while (System.nanoTime() < deadline);
  }

  void mutate(int[] r, int[] s) {

    // With a fixed single-cell start, only the rule changes
    if (singleSeed || rng.nextFloat() < pRule) {

      // Change 1 (usually) to 3 rule entries to a different state.
      // When stuck (boost > 0), sometimes change many more at once:
      // chance 15% per level (max 60%), 4 to 3 + 4*boost entries.
      int b = boost;
      int k;
      if (b > 0 && rng.nextFloat() < Math.min(0.6, 0.15 * b)) {
        k = 4 + rnd(4 * b);
      } else {
        k = rng.nextFloat() < 0.7 ? 1 : 2 + rnd(2);
      }
      k = Math.min(k, r.length);
      for (int j = 0; j < k; j++) {
        int idx = rnd(r.length);
        r[idx] = otherState(r[idx]);
      }

    } else {

      if (rng.nextFloat() < 0.7) {
        // One cell
        int i = rnd(simW);
        s[i] = otherState(s[i]);
      } else {
        // A short run of cells set to one state
        int len = Math.min(simW, 2 + rnd(7 + 8 * boost));
        int i0 = rnd(simW);
        int v = rnd(states);
        for (int j = 0; j < len; j++) {
          s[(i0 + j) % simW] = v;
        }
      }
    }
  }

  // A random state different from v
  int otherState(int v) {
    return (v + 1 + rnd(states - 1)) % states;
  }

  // Restart the current point from the best with several random mutations,
  // accepted whatever they score. The best is kept.
  void kick() {

    System.arraycopy(bestRule, 0, rule, 0, bestRule.length);
    System.arraycopy(bestStart, 0, start, 0, bestStart.length);

    int n = 4 + rnd(8 + 4 * boost);
    for (int i = 0; i < n; i++) mutate(rule, start);

    err = evaluate(rule, start);
    temp = T0;
    lastImprove = evals;
    kicks++;
  }
}

// Score as a root mean squared error per channel, 0..255
double scoreRmse(double err) {
  return Math.sqrt(err / (W * H * 3.0 * (1 + pixWeight)));
}

double rmse(double err) {
  return Math.sqrt(err / (W * H * 3.0));
}

// ================= setup / restart =================

PImage loadStartImage() {

  String[] names = { "target.png", "target.jpg", "target.jpeg", "target.gif" };
  for (String name : names) {
    if (dataFile(name).exists()) {
      PImage img = loadImage(dataPath(name));
      if (img != null && img.width > 0) {
        println("Loaded data/" + name);
        return img;
      }
    }
  }
  println("No data/target.png found, using the generated test picture (press O to open one)");
  return makeTestPicture();
}

// Simple test picture: gradient sky, a sun, a diagonal band
PImage makeTestPicture() {

  int s = 240;
  PGraphics pg = createGraphics(s, s);
  pg.beginDraw();

  color top = color(25, 35, 90);
  color bottom = color(240, 190, 110);
  for (int y = 0; y < s; y++) {
    pg.stroke(lerpColor(top, bottom, y / (float) (s - 1)));
    pg.line(0, y, s, y);
  }

  pg.noStroke();
  pg.fill(235, 70, 50);
  pg.ellipse(s * 0.6, s * 0.38, s * 0.42, s * 0.42);

  pg.fill(30, 120, 70);
  pg.quad(0, s * 0.72, s, s * 0.55, s, s * 0.75, 0, s * 0.95);

  pg.endDraw();
  return pg.get();
}

// Resize the target to the working size
void prepareTarget() {

  W = targetW;
  H = max(4, round(W * (float) source.height / source.width));
  if (H > maxH) {
    H = maxH;
    W = max(8, round(H * (float) source.width / source.height));
  }

  targetImg = source.copy();
  targetImg.resize(W, H);
  targetImg.loadPixels();

  int n = W * H;
  tr = new int[n];
  tg = new int[n];
  tb = new int[n];
  pixTT = 0;

  for (int p = 0; p < n; p++) {
    int c = targetImg.pixels[p];
    tr[p] = (c >> 16) & 0xFF;
    tg[p] = (c >> 8) & 0xFF;
    tb[p] = c & 0xFF;
    pixTT += (double) tr[p] * tr[p] + (double) tg[p] * tg[p] + (double) tb[p] * tb[p];
  }

  updateSimSize();
  prepareBlocks();
}

// Simulated size = picture plus overhang
void updateSimSize() {

  padSide = SIDE_PADS[sideIndex];
  padTop = TOP_PADS[topIndex];
  simW = W + 2 * padSide;
  simH = padTop + H;

  for (int i = 0; i < views.length; i++) views[i] = createImage(simW, simH, RGB);
}

// After the side overhang changed: widen or trim every starting row
// around its middle, so the cells above the picture stay where they were.
// New cells are random.
void changeOverhang(int newSide, int newTop) {

  int shift = SIDE_PADS[newSide] - padSide;

  sideIndex = newSide;
  topIndex = newTop;
  updateSimSize();

  for (Climber c : climbers) {
    if (singleSeed) {
      c.bestStart = seedRow();
      continue;
    }
    int[] s = new int[simW];
    for (int i = 0; i < simW; i++) {
      int j = i - shift;
      s[i] = (j >= 0 && j < c.bestStart.length) ? c.bestStart[j] : int(random(states));
    }
    c.bestStart = s;
  }

  rescoreAll();
  println("overhang: " + padSide + " cells each side, " + padTop + " generations on top");
}

// Starting row with a single state-1 cell in the middle, all else state 0
int[] seedRow() {
  int[] s = new int[simW];
  s[simW / 2] = 1;
  return s;
}

// L key: switch between an evolved starting row and a fixed single cell.
// Turning it on puts the single cell into every climber; turning it off
// keeps that row and lets the search mutate it from there (R restarts
// with random rows).
void toggleSingleSeed() {

  singleSeed = !singleSeed;

  if (singleSeed) {
    for (Climber c : climbers) c.bestStart = seedRow();
    rescoreAll();
  }

  println(singleSeed ? "starting row: single cell (fixed)" : "starting row: evolved");
}

// Cut the target into blur x blur blocks (edge blocks may be smaller)
void prepareBlocks() {

  blur = BLUR_SIZES[blurIndex];
  bw = (W + blur - 1) / blur;
  bh = (H + blur - 1) / blur;
  nBlocks = bw * bh;

  blockOf = new int[W * H];
  bN = new int[nBlocks];
  bTr = new double[nBlocks];
  bTg = new double[nBlocks];
  bTb = new double[nBlocks];

  for (int y = 0; y < H; y++) {
    for (int x = 0; x < W; x++) {
      int p = y * W + x;
      int b = (y / blur) * bw + (x / blur);
      blockOf[p] = b;
      bN[b]++;
      bTr[b] += tr[p];
      bTg[b] += tg[p];
      bTb[b] += tb[p];
    }
  }

  blockTT = 0;
  for (int b = 0; b < nBlocks; b++) {
    bTr[b] /= bN[b];
    bTg[b] /= bN[b];
    bTb[b] /= bN[b];
    blockTT += bN[b] * (bTr[b] * bTr[b] + bTg[b] * bTg[b] + bTb[b] * bTb[b]);
  }
}

// New target size or image: random rules and start rows everywhere
void restart() {

  prepareTarget();
  updatePalette();

  for (Climber c : climbers) c.randomize();

  bestErr = Double.MAX_VALUE;
  collectBest();
  resetStats();
}

// After a settings change: every climber re-scores its best,
// and the global best is picked again
void rescoreAll() {

  updatePalette();

  for (Climber c : climbers) c.restartFromBest();

  bestErr = Double.MAX_VALUE;
  collectBest();
  resetStats();
}

void resetStats() {

  history.clear();
  bestDirty = true;
  evalsAtMark = totalEvals();

  surface.setTitle("CA image fitter - " + states + " states, " + W + " x " + H + ", blur " + blur);
}

// Change the number of states, keeping every table entry whose
// neighborhood still exists (outputs wrapped with % newN)
void changeStates(int newN) {

  newN = constrain(newN, 2, MAX_STATES);
  if (newN == states) return;

  for (Climber c : climbers) {
    c.bestRule = convertRule(c.bestRule, states, newN);
    for (int i = 0; i < c.bestStart.length; i++) c.bestStart[i] %= newN;
  }

  states = newN;
  rescoreAll();

  println(states + " states");
}

int[] convertRule(int[] old, int oN, int nN) {

  int[] r = new int[nN * nN * nN];

  for (int l = 0; l < nN; l++) {
    for (int c = 0; c < nN; c++) {
      for (int rr = 0; rr < nN; rr++) {
        int idx = l * nN * nN + c * nN + rr;
        if (l < oN && c < oN && rr < oN) {
          r[idx] = old[l * oN * oN + c * oN + rr] % nN;
        } else {
          r[idx] = int(random(nN));
        }
      }
    }
  }
  return r;
}

// Hue palette for the raw view (as updatePalette() in sketch_1dCa)
void updatePalette() {

  huePalette = new color[states];

  colorMode(HSB, 360, 100, 100);
  for (int i = 0; i < states; i++) {
    float hue = map(i, 0, states, 0, 360);
    huePalette[i] = color(hue, 85, 95);
  }
  colorMode(RGB, 255);

  huePalette[0] = color(0);
}

// ================= drawing =================

void renderBest() {

  // Re-score the best: fills the viewer's grid, block counts and palette X
  viewer.evaluate(bestRule, bestStart);
  bestPixErr = viewer.lastPixErr;
  bestBlockErr = viewer.lastBlockErr;

  int S = states;
  double[] X = viewer.X;
  int[] g = viewer.grid;

  color[] fitted = new color[S];
  for (int k = 0; k < S; k++) {
    fitted[k] = color(clamp255(X[k * 3]), clamp255(X[k * 3 + 1]), clamp255(X[k * 3 + 2]));
  }

  // Blurred view: each block in its mixed color, sum_k f_k * c_k
  color[] blockCol = new color[nBlocks];
  for (int b = 0; b < nBlocks; b++) {
    double r = 0, gg = 0, bl = 0;
    for (int k = 0; k < S; k++) {
      double f = viewer.bCnt[b * S + k] / (double) bN[b];
      r += f * X[k * 3];
      gg += f * X[k * 3 + 1];
      bl += f * X[k * 3 + 2];
    }
    blockCol[b] = color(clamp255(r), clamp255(gg), clamp255(bl));
  }

  fillView(views[0], g, fitted, null);
  fillView(views[1], g, fitted, blockCol);
  fillView(views[2], g, huePalette, null);
}

// Draw grid g into img with palette pal. The overhang is dimmed; inside the
// scored area blockCol (if given) replaces each pixel with its block's color.
void fillView(PImage img, int[] g, color[] pal, color[] blockCol) {

  int S = states;

  // Overhang is drawn dimmed: same colors, blended toward the background
  color[] dim = new color[S];
  for (int k = 0; k < S; k++) dim[k] = lerpColor(pal[k], color(25), 0.55);

  img.loadPixels();

  for (int y = 0; y < simH; y++) {
    for (int x = 0; x < simW; x++) {
      int q = y * simW + x;
      int px = x - padSide, py = y - padTop;
      boolean scored = px >= 0 && px < W && py >= 0;
      if (!scored) {
        img.pixels[q] = dim[g[q]];
      } else if (blockCol != null) {
        img.pixels[q] = blockCol[blockOf[py * W + px]];
      } else {
        img.pixels[q] = pal[g[q]];
      }
    }
  }

  img.updatePixels();
}

float clamp255(double v) {
  return (float) Math.max(0, Math.min(255, v));
}

// Whole-number scale at which the simulation (overhang included) fits a
// box x box panel. Panels of one size share it, so the target and the
// scored areas line up.
int panelScale(int box) {
  return max(1, floor(min(box / (float) simW, box / (float) simH)));
}

// Draw an image scaled by s, centered in a box x box square
void drawPanel(PImage img, int x, int y, int box, int s) {

  noFill();
  stroke(60);
  rect(x - 1, y - 1, box + 1, box + 1);
  noStroke();

  int w = img.width * s, h = img.height * s;
  image(img, x + (box - w) / 2, y + (box - h) / 2, w, h);
}

// Target drawn where the scored area sits in a simulation panel
void drawTargetPanel(int x, int y, int box, int s) {

  noFill();
  stroke(60);
  rect(x - 1, y - 1, box + 1, box + 1);
  noStroke();

  int ox = x + (box - simW * s) / 2 + padSide * s;
  int oy = y + (box - simH * s) / 2 + padTop * s;
  image(targetImg, ox, oy, W * s, H * s);
}

// Small caption in the top-left corner of a panel
void panelLabel(String label, int x, int y) {
  textSize(12);
  fill(0, 160);
  noStroke();
  rect(x, y, textWidth(label) + 8, 16);
  fill(220);
  text(label, x + 4, y + 12);
  textSize(14);
}

// Simulation panel with the scored area outlined
void drawSimPanel(PImage img, int x, int y, int box, int s) {

  drawPanel(img, x, y, box, s);

  if (padSide > 0 || padTop > 0) {
    int ox = x + (box - simW * s) / 2 + padSide * s;
    int oy = y + (box - simH * s) / 2 + padTop * s;
    noFill();
    stroke(255, 140);
    rect(ox - 1, oy - 1, W * s + 1, H * s + 1);
    noStroke();
  }
}

void drawInfo() {

  int x = LEFT_X;
  int y = TOP_Y + BOX + 40;
  int lh = 20;

  long accepted = 0, kicks = 0;
  for (Climber c : climbers) {
    accepted += c.accepted;
    kicks += c.kicks;
  }

  fill(220);
  text("RMSE  blurred (" + blur + "x" + blur + "): " + nf((float) rmse(bestBlockErr), 0, 2)
    + "    per pixel: " + nf((float) rmse(bestPixErr), 0, 2), x, y);
  y += lh;
  text("States: " + states + "    rule entries: " + bestRule.length
    + "    scored: " + W + " x " + H + "    overhang: " + padSide + " each side, "
    + padTop + " on top", x, y);
  y += lh;
  text("Evaluations: " + totalEvals() + "    (" + round(evalsPerSec) + " / s, "
    + nClimbers + " threads)", x, y);
  y += lh;
  text("Accepted: " + accepted + "    kicks: " + kicks
    + "    since last best: " + nf((float) ((totalEvals() - lastBestEval) / 1e6), 0, 1) + "M evals"
    + "    boost: " + boost + "/" + MAX_BOOST, x, y);
  y += lh;
  text("Mode: " + (anneal ? "annealing" : "hill climbing")
    + (paused ? "    [PAUSED]" : ""), x, y);
  y += lh;
  if (singleSeed) {
    text("Mutations: rule only    (starting row: single cell, L to evolve it)", x, y);
  } else {
    text("Mutations: " + round(pRule * 100) + "% rule / " + round((1 - pRule) * 100)
      + "% start row    (L for a single-cell start)", x, y);
  }
  y += lh;

  // Each climber's best score
  String s = "Climbers:";
  for (Climber c : climbers) s += "  " + nf((float) scoreRmse(c.bestErr), 0, 1);
  fill(170);
  text(s, x, y);
  y += lh + 6;

  fill(140);
  text("O open  R restart  SPACE pause  +/- states  [/] size  B blur  X/Y overhang", x, y);
  y += lh;
  text("L single cell  K kick  A anneal  V view  ,/. mutation mix  P print  S save", x, y);
}

// Best score over time
void drawHistory(int x, int y, int w, int h) {

  noFill();
  stroke(60);
  rect(x, y, w, h);

  fill(140);
  noStroke();
  text("Score over time (RMSE)", x + 6, y + 16);

  if (history.size() < 2) return;

  float lo = history.min();
  float hi = history.max();
  if (hi - lo < 1e-3) hi = lo + 1e-3;

  fill(140);
  text(nf(hi, 0, 2), x + w - 50, y + 16);
  text(nf(lo, 0, 2), x + w - 50, y + h - 6);

  stroke(120, 200, 255);
  noFill();
  beginShape();
  for (int i = 0; i < history.size(); i++) {
    float px = map(i, 0, HISTORY_MAX - 1, x + 4, x + w - 4);
    float py = map(history.get(i), lo, hi, y + h - 10, y + 24);
    vertex(px, py);
  }
  endShape();
  noStroke();
}

// ================= output =================

// Rule number in the sketch_1dCa encoding: entry 0 is the least significant digit
BigInteger ruleNumber(int[] rule) {

  BigInteger n = BigInteger.valueOf(states);
  BigInteger code = BigInteger.ZERO;
  for (int i = rule.length - 1; i >= 0; i--) {
    code = code.multiply(n).add(BigInteger.valueOf(rule[i]));
  }
  return code;
}

String digits(int[] a) {

  StringBuilder sb = new StringBuilder();
  for (int v : a) sb.append(Character.forDigit(v, 36));
  return sb.toString();
}

void printBest() {

  println("---");
  println(states + "-state rule " + ruleNumber(bestRule));
  println("rule table (entry 0 first): " + digits(bestRule));
  println("start row (" + simW + " cells, overhang included): " + digits(bestStart));
  println("RMSE blurred " + nf((float) rmse(bestBlockErr), 0, 3)
    + ", per pixel " + nf((float) rmse(bestPixErr), 0, 3)
    + "  scored " + W + " x " + H + ", blur " + blur
    + ", overhang " + padSide + " each side, " + padTop + " on top");
}

void saveBest() {

  String stamp = year() + nf(month(), 2) + nf(day(), 2) + "-" + nf(hour(), 2) + nf(minute(), 2) + nf(second(), 2);

  saveFrame("output/fit-" + stamp + ".png");

  String[] lines = {
    "states: " + states,
    "scored size: " + W + " x " + H,
    "overhang: " + padSide + " cells each side, " + padTop + " generations on top",
    "simulated size: " + simW + " x " + simH,
    "blur: " + blur,
    "rmse blurred: " + rmse(bestBlockErr),
    "rmse per pixel: " + rmse(bestPixErr),
    "rule number: " + ruleNumber(bestRule),
    "rule table (entry 0 first): " + digits(bestRule),
    "start row (overhang included): " + digits(bestStart)
  };
  saveStrings("output/fit-" + stamp + ".txt", lines);

  println("Saved output/fit-" + stamp + ".png and .txt");
}

// ================= input =================

void imageSelected(File selection) {
  if (selection != null) pendingPath = selection.getAbsolutePath();
}

void keyPressed() {

  if (key == 'o' || key == 'O') {
    selectInput("Pick a target image", "imageSelected");
  }

  if (key == 'r' || key == 'R') {
    restart();
  }

  if (key == ' ') {
    paused = !paused;
  }

  if (key == '+' || key == '=') {
    changeStates(states + 1);
  }

  if (key == '-' || key == '_') {
    changeStates(states - 1);
  }

  if (key == ']') {
    targetW = min(targetW + 10, 160);
    println("working width " + targetW);
    restart();
  }

  if (key == '[') {
    targetW = max(targetW - 10, 20);
    println("working width " + targetW);
    restart();
  }

  if (key == 'b' || key == 'B') {
    blurIndex = (blurIndex + 1) % BLUR_SIZES.length;
    prepareBlocks();
    rescoreAll();
    println("blur " + blur);
  }

  if (key == 'x' || key == 'X') {
    changeOverhang((sideIndex + 1) % SIDE_PADS.length, topIndex);
  }

  if (key == 'y' || key == 'Y') {
    changeOverhang(sideIndex, (topIndex + 1) % TOP_PADS.length);
  }

  if (key == 'l' || key == 'L') {
    toggleSingleSeed();
  }

  if (key == 'k' || key == 'K') {
    for (Climber c : climbers) c.kick();
  }

  if (key == 'a' || key == 'A') {
    anneal = !anneal;
    // Every climber continues from its own best
    for (Climber c : climbers) c.restartFromBest();
  }

  if (key == 'v' || key == 'V') {
    viewMode = (viewMode + 1) % 3;
  }

  if (key == '.') {
    pRule = min(pRule + 0.1, 0.95);
  }

  if (key == ',') {
    pRule = max(pRule - 0.1, 0.05);
  }

  if (key == 'p' || key == 'P') {
    printBest();
  }

  if (key == 's' || key == 'S') {
    saveBest();
  }
}
