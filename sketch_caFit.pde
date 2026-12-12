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
// Speed: a candidate is tested by changing the current simulation in place
// and undoing the change if it is rejected. Only cells that can differ are
// recomputed: each climber knows which rule entries are used in which rows,
// so a mutated rule entry forces a full recompute only of the rows that use
// it, and elsewhere just the neighbors of changed cells are recomputed (a
// mutation of an unused entry costs almost nothing). The score is kept as
// exact integer statistics that are updated per changed cell. When a
// mutation turns out to change a large part of the picture (common: CA
// rules are chaotic), the candidate is finished in a second buffer and
// scored from scratch instead, which is cheaper than many small updates and
// needs no undo. The climbers keep searching while the window is drawn. Set VERIFY to true to check
// every fast evaluation against a full recomputation (slow, for debugging).
//
// Target: data/target.png (or .jpg) if present, otherwise a generated
// test picture. Press O to pick any image file.
//
// Controls:
//   O      Open a target image
//   R      Restart with new random rules and starting rows
//   SPACE  Pause / resume the search
//   +  -   More / fewer states (2..MAX_STATES), keeps as much of the rules as fits
//   [  ]   Narrower / wider working resolution (restarts)
//   B      Cycle blur block size (1, 2, 3, 4, 6, 8)
//   X      Cycle side overhang (SIDE_PADS cells on each side)
//   Y      Cycle top overhang (TOP_PADS generations)
//   L      Starting row: evolved (random at first) / fixed single cell.
//          With single cell on, the row is all state 0 with one state-1
//          cell in the middle, and only the rule is mutated.
//   K      Kick all climbers (the best found is kept)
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

// Debug: check every fast (incremental) evaluation against a full one
boolean VERIFY = false;

// Most rule entries one mutation can change (3 + 4 * MAX_BOOST), with room
final int RULE_LOG = 8 + 4 * MAX_BOOST;

// Largest row-usage index per climber, in longs (8 bytes each). Above this
// (very many states) every row using a mutated entry is assumed to change.
final long ROW_INDEX_MAX_WORDS = 2000000;

// ---------------- target ----------------

PImage source;             // full-size target picture
PImage targetImg;          // resized to W x H
int W, H;                  // working size (cells x generations)
int[] tr, tg, tb;          // target channels, one entry per pixel
long[] tPack;              // per pixel: 1 | r << 16 | g << 32 | b << 48, for one-add sums
double pixTT;              // sum of r^2 + g^2 + b^2 over the target pixels
volatile String pendingPath = null;  // set by the file dialog thread

// Grid cell -> scored pixel index (y * W + x), or -1 in the overhang
int[] scoreIndex;

// Blocks for the blurred comparison
int blur;
int bw, bh, nBlocks;
int[] blockOf;             // block index of each pixel
int[] bN;                  // pixels per block
long[] bTs;                // per block: summed target r, g, b
double blockTT;            // sum over blocks of n * |mean|^2
// Blocks of equal pixel count form a class (interior, right edge, bottom
// edge, corner), so the statistics can stay integers per class
int nClasses;
int[] blockClass;
double[] classInvN;        // 1 / pixels per block, per class

// ---------------- search ----------------

Climber[] climbers;
java.util.concurrent.ExecutorService pool;
java.util.ArrayList<java.util.concurrent.Future> running =
  new java.util.ArrayList<java.util.concurrent.Future>();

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

  // Collect the search batch started last frame. Everything below that
  // changes settings or reads climber genomes runs while no batch runs.
  waitForSearch();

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

  // Start the next batch; it runs while this frame is drawn
  if (!paused) launchSearch();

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

// Start every climber for budgetMs in the background. Settings only change
// between batches (draw and keyPressed wait for the batch first), so the
// climbers can read the target and settings without locking.
void launchSearch() {

  final long deadline = System.nanoTime() + budgetMs * 1000000L;

  for (final Climber c : climbers) {
    running.add(pool.submit(new Runnable() {
      public void run() {
        c.runUntil(deadline);
      }
    }));
  }
}

// Wait until the running batch (if any) has finished
void waitForSearch() {

  for (java.util.concurrent.Future f : running) {
    try {
      f.get();
    } catch (java.util.concurrent.ExecutionException ex) {
      ex.getCause().printStackTrace();
    } catch (InterruptedException ex) {
      Thread.currentThread().interrupt();
    }
  }
  running.clear();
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

// Score statistics of the scored area of one grid. They are exact
// integers, so they can be updated cell by cell (applyChange) and undone
// without any rounding drift.
class Stats {

  int S = -1;              // number of states the buffers are sized for
  long[] cnt, sR, sG, sB;  // per state: pixel count and summed target color
  int[] bCnt;              // per block, per state: pixel count
  long[] Gi;               // per class, S x S: sum over its blocks of cnt_bk * cnt_bj
  long[] Ri;               // per class, S x 3: sum over its blocks of cnt_bk * block target sum
  int[] present;
  long[] acc;              // per state: packed count / r / g / b of a run of pixels

  void ensure() {

    if (S != states || bCnt.length != nBlocks * states || Gi.length != nClasses * states * states) {
      S = states;
      cnt = new long[S];
      sR = new long[S];
      sG = new long[S];
      sB = new long[S];
      bCnt = new int[nBlocks * S];
      Gi = new long[nClasses * S * S];
      Ri = new long[nClasses * S * 3];
      present = new int[S];
      acc = new long[S];
    }
  }

  // From scratch, for grid g
  void rebuild(int[] g) {

    ensure();

    int S = this.S;
    int SS = S * S, S3 = S * 3;

    java.util.Arrays.fill(Gi, 0);
    java.util.Arrays.fill(Ri, 0);

    countPixels(g);

    // Block statistics from the block counts

    for (int b = 0; b < nBlocks; b++) {

      int base = b * S;
      int np = 0;
      for (int k = 0; k < S; k++) {
        if (bCnt[base + k] > 0) present[np++] = k;
      }

      int gBase = blockClass[b] * SS;
      int rBase = blockClass[b] * S3;
      long br = bTs[b * 3], bg = bTs[b * 3 + 1], bb = bTs[b * 3 + 2];

      for (int a = 0; a < np; a++) {
        int k = present[a];
        long ck = bCnt[base + k];
        Ri[rBase + k * 3] += ck * br;
        Ri[rBase + k * 3 + 1] += ck * bg;
        Ri[rBase + k * 3 + 2] += ck * bb;
        for (int c = a; c < np; c++) {
          int j = present[c];
          long v = ck * bCnt[base + j];
          Gi[gBase + k * S + j] += v;
          if (j != k) Gi[gBase + j * S + k] += v;
        }
      }
    }
  }

  // Add a packed count / r / g / b sum to state k
  void flush(int k, long v) {
    if (v == 0) return;
    cnt[k] += v & 0xFFFF;
    sR[k] += (v >>> 16) & 0xFFFF;
    sG[k] += (v >>> 32) & 0xFFFF;
    sB[k] += v >>> 48;
  }

  // Pixel counts, color sums and block counts of the scored area. Per
  // state, the count and color sums are packed into one long (16 bits
  // each) so each pixel needs one add instead of four.
  void countPixels(int[] g) {

    int S = this.S;
    long[] acc = this.acc;
    long[] pack = tPack;
    int w = W, h = H, bl = blur, bwl = bw, sw = simW, pt = padTop, ps = padSide;

    java.util.Arrays.fill(cnt, 0);
    java.util.Arrays.fill(sR, 0);
    java.util.Arrays.fill(sG, 0);
    java.util.Arrays.fill(sB, 0);
    java.util.Arrays.fill(bCnt, 0);
    java.util.Arrays.fill(acc, 0);

    int run = 0;
    for (int y = 0; y < h; y++) {

      int gRow = (pt + y) * sw + ps;
      int tRow = y * w;
      int bRow = (y / bl) * bwl;

      for (int x = 0, bx = 0; x < w; bx++) {
        int base = (bRow + bx) * S;
        int xEnd = Math.min(x + bl, w);
        for (; x < xEnd; x++) {
          int k = g[gRow + x];
          acc[k] += pack[tRow + x];
          bCnt[base + k]++;
        }
      }

      run += w;
      if (run + w > 256 || y == h - 1) {
        for (int k = 0; k < S; k++) {
          flush(k, acc[k]);
          acc[k] = 0;
        }
        run = 0;
      }
    }
  }

  // Grid cell q changes from state 'from' to state 'to': update the
  // statistics. Returns false (and does nothing) for overhang cells.
  boolean applyChange(int q, int from, int to) {

    int p = scoreIndex[q];
    if (p < 0) return false;

    int S = this.S;

    int r = tr[p], gg = tg[p], bl = tb[p];
    cnt[from]--;
    cnt[to]++;
    sR[from] -= r;
    sR[to] += r;
    sG[from] -= gg;
    sG[to] += gg;
    sB[from] -= bl;
    sB[to] += bl;

    // Block counts c change by -1 at 'from' and +1 at 'to'; the products
    // c_k * c_j in Gi change only in row/column 'from' and 'to'
    int b = blockOf[p];
    int base = b * S;
    int gBase = blockClass[b] * S * S;
    long co = bCnt[base + from];
    long cq = bCnt[base + to];

    for (int j = 0; j < S; j++) {
      if (j == from || j == to) continue;
      long cj = bCnt[base + j];
      if (cj == 0) continue;
      Gi[gBase + from * S + j] -= cj;
      Gi[gBase + j * S + from] -= cj;
      Gi[gBase + to * S + j] += cj;
      Gi[gBase + j * S + to] += cj;
    }
    Gi[gBase + from * S + from] += 1 - 2 * co;
    Gi[gBase + to * S + to] += 2 * cq + 1;
    long d = co - cq - 1;
    Gi[gBase + from * S + to] += d;
    Gi[gBase + to * S + from] += d;

    bCnt[base + from]--;
    bCnt[base + to]++;

    int rBase = blockClass[b] * S * 3;
    long br = bTs[b * 3], bg = bTs[b * 3 + 1], bb = bTs[b * 3 + 2];
    Ri[rBase + from * 3] -= br;
    Ri[rBase + from * 3 + 1] -= bg;
    Ri[rBase + from * 3 + 2] -= bb;
    Ri[rBase + to * 3] += br;
    Ri[rBase + to * 3 + 1] += bg;
    Ri[rBase + to * 3 + 2] += bb;

    return true;
  }
}

// A simulation buffer, its statistics, and the scoring.
class Evaluator {

  int[] grid;              // space-time diagram, simW x simH (overhang included)
  Stats st = new Stats();  // statistics of grid

  // Scratch for the palette fit
  int PS = -1;             // number of states the scratch is sized for
  double[] G, Rm, X, L;    // X = fitted palette (r,g,b per state)
  double lastPixErr, lastBlockErr;

  void ensureBuffers() {

    if (grid == null || grid.length != simW * simH) grid = new int[simW * simH];
    st.ensure();

    if (PS != states) {
      PS = states;
      G = new double[PS * PS];
      L = new double[PS * PS];
      Rm = new double[PS * 3];
      X = new double[PS * 3];
    }
  }

  // Simulate from scratch, rebuild the statistics and score
  double fullEvaluate(int[] rule, int[] start) {
    ensureBuffers();
    simulateFull(rule, start);
    st.rebuild(grid);
    return errorFromStats(st);
  }

  // Row 0 = start, then simH-1 generations, simW wide, with wrap-around
  // edges (same rolling neighborhood loop as step() in sketch_1dCa)
  void simulateFull(int[] rule, int[] start) {
    System.arraycopy(start, 0, grid, 0, simW);
    simulateRows(grid, rule, 1);
  }

  // Compute rows fromRow..simH-1 of g from the rows above
  void simulateRows(int[] g, int[] rule, int fromRow) {

    int n = states;
    int s2 = n * n;
    int sw = simW;

    for (int y = fromRow; y < simH; y++) {

      int prev = (y - 1) * sw;
      int cur = y * sw;

      int left = g[prev + sw - 1];
      int center = g[prev];

      // Last cell (wraps to column 0) handled after the loop
      for (int i = 0; i < sw - 1; i++) {
        int right = g[prev + i + 1];
        g[cur + i] = rule[left * s2 + center * n + right];
        left = center;
        center = right;
      }
      g[cur + sw - 1] = rule[left * s2 + center * n + g[prev]];
    }
  }

  // Score from statistics s. Lower is better. Also leaves the fitted
  // palette in X.
  //
  // Per-pixel term: each state drawn in the mean target color of its pixels
  // (the best palette for a pixel match):  sum|t|^2 - sum_k |S_k|^2 / n_k
  //
  // Blurred term: per block, the CA's color is sum_k f_k * c_k where f_k is
  // the fraction of the block in state k. The palette c minimizing the
  // block error is the least-squares solution of G c = R with
  //   G[k][j] = sum_b cnt_bk * cnt_bj / n_b,   R[k] = sum_b cnt_bk * T_b
  // and then the error is  sum_b n_b |T_b|^2 - R . c
  double errorFromStats(Stats s) {

    int S = s.S;
    int SS = S * S, S3 = S * 3;
    long[] cnt = s.cnt, sR = s.sR, sG = s.sG, sB = s.sB, Gi = s.Gi, Ri = s.Ri;

    double pe = pixTT;
    for (int k = 0; k < S; k++) {
      if (cnt[k] > 0) {
        double r = sR[k], gg = sG[k], b = sB[k];
        pe -= (r * r + gg * gg + b * b) / cnt[k];
      }
    }
    lastPixErr = Math.max(pe, 0);

    for (int i = 0; i < SS; i++) {
      double v = 0;
      for (int m = 0; m < nClasses; m++) v += Gi[m * SS + i] * classInvN[m];
      G[i] = v;
    }
    // Tiny ridge so unused states solve to 0
    for (int k = 0; k < S; k++) G[k * S + k] += 1e-3;

    for (int i = 0; i < S3; i++) {
      double v = 0;
      for (int m = 0; m < nClasses; m++) v += Ri[m * S3 + i] * classInvN[m];
      Rm[i] = v;
    }

    solvePalette(S);

    double be = blockTT;
    for (int i = 0; i < S3; i++) be -= Rm[i] * X[i];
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

// One independent hill climber with its own random generator.
//
// A candidate is made by mutating the current rule / starting row in place
// (logged), then updating the grid in place (logged) and the statistics.
// If the candidate is rejected, both logs are undone.
class Climber extends Evaluator {

  int[] rule, start;           // current point (changed in place while testing)
  double err;
  int[] bestRule, bestStart;   // this climber's best
  double bestErr;
  double temp = T0;

  long evals = 0;
  long accepted = 0;
  long lastImprove = 0;
  int improvements = 0;
  int kicks = 0;

  java.util.SplittableRandom rng = new java.util.SplittableRandom();

  // Undo logs of the candidate being tested
  int[] ruleLogIdx = new int[RULE_LOG], ruleLogOld = new int[RULE_LOG];
  int ruleLogN = 0;
  int[] startLogIdx, startLogOld;
  int startLogN = 0;
  int[] cellLogPos, cellLogOld; // changed grid cells, in row order
  int cellLogN = 0;
  int scoredChanges = 0;

  // When a candidate changes many cells, updating everything in place (and
  // undoing it) costs more than simulating and scoring from scratch. Past
  // bulkLimit changes the candidate switches to "bulk": the rest of it is
  // simulated into gridB and scored into 'spare', and if it is accepted
  // those replace grid and st. A rejected bulk candidate needs no undo.
  int[] gridB;
  Stats spare = new Stats();
  boolean bulk = false;
  int bulkLimit;
  int bulkFirstRow;            // first changed row of a bulk candidate

  // Which rule entries the current grid uses in which rows: bit y of
  // rowsUsed[idx * rw + y / 64] is set if entry idx computes a cell of row y
  long[] rowsUsed;
  int rw;
  boolean rowIndex;            // false: too many entries, assume every row
  long[] rowsToRedo;           // rows using a mutated entry (this candidate)

  // Columns changed in the previous row / this row, deduplicated by stamp
  int[] prevCols, nextCols, stamp;
  int stampGen = 0;

  Evaluator checker;           // VERIFY only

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
    resetCurrent();

    bestErr = err;
    temp = T0;
    lastImprove = evals;
  }

  // Full evaluation of the current point; (re)builds all buffers and indexes
  void resetCurrent() {

    err = fullEvaluate(rule, start);
    bulk = false;
    bulkLimit = Math.max(16, W * H / 32);

    int cells = simW * simH;
    if (gridB == null || gridB.length != cells) gridB = new int[cells];
    if (cellLogPos == null || cellLogPos.length != cells) {
      cellLogPos = new int[cells];
      cellLogOld = new int[cells];
    }
    if (prevCols == null || prevCols.length != simW) {
      prevCols = new int[simW];
      nextCols = new int[simW];
      stamp = new int[simW];
      stampGen = 0;
      startLogIdx = new int[simW];
      startLogOld = new int[simW];
    }

    rw = (simH + 63) >>> 6;
    if (rowsToRedo == null || rowsToRedo.length != rw) rowsToRedo = new long[rw];

    long words = (long) rule.length * rw;
    rowIndex = words <= ROW_INDEX_MAX_WORDS;
    if (rowIndex) {
      if (rowsUsed == null || rowsUsed.length != words) rowsUsed = new long[(int) words];
      rebuildRowsUsed(1);
    } else {
      rowsUsed = null;
    }

    cellLogN = 0;
    ruleLogN = 0;
    startLogN = 0;
  }

  // Recompute the row-usage index for rows fromRow..simH-1 (row y uses the
  // entries computed from row y-1, so rows before fromRow are unaffected)
  void rebuildRowsUsed(int fromRow) {

    if (fromRow >= simH) return;

    int rwl = rw;
    int w0 = fromRow >>> 6;
    long keep = (1L << (fromRow & 63)) - 1;  // bits of rows below fromRow in word w0

    for (int base = 0; base < rowsUsed.length; base += rwl) {
      rowsUsed[base + w0] &= keep;
      for (int w = w0 + 1; w < rwl; w++) rowsUsed[base + w] = 0;
    }

    int n = states, s2 = n * n, sw = simW;
    int[] g = grid;

    for (int y = fromRow; y < simH; y++) {

      int prev = (y - 1) * sw;
      int w = y >>> 6;
      long bit = 1L << (y & 63);

      int left = g[prev + sw - 1];
      int center = g[prev];
      for (int i = 0; i < sw; i++) {
        int right = g[prev + (i + 1 < sw ? i + 1 : 0)];
        rowsUsed[(left * s2 + center * n + right) * rwl + w] |= bit;
        left = center;
        center = right;
      }
    }
  }

  void runUntil(long deadline) {

    do {
      for (int rep = 0; rep < 20; rep++) step();

      // Stuck for a long time: shake up the current point
      if (!anneal && evals - lastImprove > kickAfter) kick();

    } while (System.nanoTime() < deadline);
  }

  // Test one candidate
  void step() {

    ruleLogN = 0;
    startLogN = 0;
    mutate();

    double e = evaluateDelta();
    evals++;

    if (VERIFY) verify(e);

    boolean accept = e <= err;
    if (!accept && anneal && temp > 1e-6) {
      double delta = (e - err) / (W * H * 3.0); // per-channel MSE units
      accept = rng.nextDouble() < Math.exp(-delta / temp);
    }
    if (anneal) temp = Math.max(temp * T_DECAY, 1e-4);

    if (accept) {
      if (bulk) {
        // The candidate lives in gridB / spare: make it current
        int[] tg = grid;
        grid = gridB;
        gridB = tg;
        Stats ts = st;
        st = spare;
        spare = ts;
        bulk = false;
        if (rowIndex) rebuildRowsUsed(bulkFirstRow + 1);
      } else if (cellLogN > 0 && rowIndex) {
        // The grid changed: rows after the first changed row may now use
        // other rule entries
        rebuildRowsUsed(cellLogPos[0] / simW + 1);
      }

      err = e;
      accepted++;

      if (e < bestErr) {
        System.arraycopy(rule, 0, bestRule, 0, rule.length);
        System.arraycopy(start, 0, bestStart, 0, start.length);
        bestErr = e;
        improvements++;
        lastImprove = evals;
      }
    } else {
      undoCandidate();
    }
  }

  // Update the grid and statistics in place for the mutated rule / start
  // row, recomputing only cells that can differ. Returns the new score.
  double evaluateDelta() {

    cellLogN = 0;
    scoredChanges = 0;
    bulk = false;

    int n = states, s2 = n * n, sw = simW;
    int[] g = grid;
    int[] r = rule;

    // Rows that use a rule entry that really changed (an entry may have
    // been hit twice, possibly back to its old value)
    java.util.Arrays.fill(rowsToRedo, 0);
    boolean anyRule = false;
    for (int a = 0; a < ruleLogN; a++) {
      int idx = ruleLogIdx[a];
      boolean first = true;
      for (int b = 0; b < a; b++) {
        if (ruleLogIdx[b] == idx) {
          first = false;
          break;
        }
      }
      if (!first || r[idx] == ruleLogOld[a]) continue;
      anyRule = true;
      if (rowIndex) {
        int base = idx * rw;
        for (int w = 0; w < rw; w++) rowsToRedo[w] |= rowsUsed[base + w];
      }
    }
    if (anyRule && !rowIndex) java.util.Arrays.fill(rowsToRedo, -1L);

    // Row 0: changed starting cells
    int prevCount = 0;
    for (int a = 0; a < startLogN; a++) {
      int c = startLogIdx[a];
      if (g[c] != start[c]) {
        recordChange(c, g[c], start[c]);
        prevCols[prevCount++] = c;
      }
    }

    for (int y = 1; y < simH; y++) {

      boolean redo = ((rowsToRedo[y >>> 6] >>> (y & 63)) & 1L) != 0;

      if (!redo && prevCount == 0) {
        // This row is unchanged; jump to the next row that uses a
        // mutated entry (or stop: the rest of the grid is unchanged)
        int ny = nextRowToRedo(y + 1);
        if (ny < 0) break;
        y = ny - 1;
        continue;
      }

      int prev = (y - 1) * sw;
      int cur = y * sw;
      int nextCount = 0;

      if (redo) {
        // A mutated entry is used somewhere in this row: whole row
        int left = g[prev + sw - 1];
        int center = g[prev];
        for (int i = 0; i < sw; i++) {
          int right = g[prev + (i + 1 < sw ? i + 1 : 0)];
          int nv = r[left * s2 + center * n + right];
          int q = cur + i;
          int ov = g[q];
          if (nv != ov) {
            recordChange(q, ov, nv);
            nextCols[nextCount++] = i;
          }
          left = center;
          center = right;
        }
      } else {
        // Only cells next to a changed cell of the previous row can change
        if (++stampGen == Integer.MAX_VALUE) {
          java.util.Arrays.fill(stamp, 0);
          stampGen = 1;
        }
        int sg = stampGen;

        for (int a = 0; a < prevCount; a++) {
          int c = prevCols[a];
          for (int d = -1; d <= 1; d++) {
            int i = c + d;
            if (i < 0) i += sw;
            else if (i >= sw) i -= sw;
            if (stamp[i] == sg) continue;
            stamp[i] = sg;

            int left = g[prev + (i > 0 ? i - 1 : sw - 1)];
            int center = g[prev + i];
            int right = g[prev + (i + 1 < sw ? i + 1 : 0)];
            int nv = r[left * s2 + center * n + right];
            int q = cur + i;
            int ov = g[q];
            if (nv != ov) {
              recordChange(q, ov, nv);
              nextCols[nextCount++] = i;
            }
          }
        }
      }

      int[] t = prevCols;
      prevCols = nextCols;
      nextCols = t;
      prevCount = nextCount;

      // Changing a lot: finish this candidate from scratch instead
      if (scoredChanges > bulkLimit || cellLogN > 4 * bulkLimit) return goBulk(y);
    }

    // Scored area unchanged: same statistics, same score
    if (scoredChanges == 0) return err;

    // Few changes: update the statistics cell by cell
    for (int i = 0; i < cellLogN; i++) {
      int q = cellLogPos[i];
      st.applyChange(q, cellLogOld[i], grid[q]);
    }
    return errorFromStats(st);
  }

  // First row >= from that uses a mutated entry, or -1
  int nextRowToRedo(int from) {

    if (from >= simH) return -1;

    int w = from >>> 6;
    long word = rowsToRedo[w] & (-1L << (from & 63));

    while (true) {
      if (word != 0) {
        int y = (w << 6) + Long.numberOfTrailingZeros(word);
        return y < simH ? y : -1;
      }
      if (++w >= rw) return -1;
      word = rowsToRedo[w];
    }
  }

  void recordChange(int q, int ov, int nv) {

    cellLogPos[cellLogN] = q;
    cellLogOld[cellLogN] = ov;
    cellLogN++;
    grid[q] = nv;
    if (scoreIndex[q] >= 0) scoredChanges++;
    // (the statistics are updated at the end, unless this goes bulk)
  }

  // Rows 0..y of grid hold the candidate (changed in place). Copy them to
  // gridB, put grid back as it was (st is still untouched), then simulate
  // the remaining rows into gridB and score it into spare.
  double goBulk(int y) {

    int sw = simW;
    bulkFirstRow = cellLogPos[0] / sw;

    System.arraycopy(grid, 0, gridB, 0, (y + 1) * sw);
    for (int i = cellLogN - 1; i >= 0; i--) grid[cellLogPos[i]] = cellLogOld[i];
    cellLogN = 0;

    simulateRows(gridB, rule, y + 1);
    spare.rebuild(gridB);
    bulk = true;
    return errorFromStats(spare);
  }

  // Put grid, statistics, rule and start row back as before the candidate
  void undoCandidate() {

    // A bulk candidate left grid and st untouched. Otherwise undo the
    // logged cells; for overhang cells applyChange does nothing, so this is
    // also right when the statistics were never updated.
    if (!bulk) {
      for (int i = cellLogN - 1; i >= 0; i--) {
        int q = cellLogPos[i];
        int ov = cellLogOld[i];
        int cv = grid[q];
        grid[q] = ov;
        st.applyChange(q, cv, ov);
      }
    }
    cellLogN = 0;
    bulk = false;

    for (int i = startLogN - 1; i >= 0; i--) start[startLogIdx[i]] = startLogOld[i];
    for (int i = ruleLogN - 1; i >= 0; i--) rule[ruleLogIdx[i]] = ruleLogOld[i];
    startLogN = 0;
    ruleLogN = 0;
  }

  // Mutate the current rule or starting row in place (logged for undo)
  void mutate() {

    // With a fixed single-cell start, only the rule changes
    if (singleSeed || rng.nextDouble() < pRule) {

      // Change 1 (usually) to 3 rule entries to a different state.
      // When stuck (boost > 0), sometimes change many more at once:
      // chance 15% per level (max 60%), 4 to 3 + 4*boost entries.
      int b = boost;
      int k;
      if (b > 0 && rng.nextDouble() < Math.min(0.6, 0.15 * b)) {
        k = 4 + rnd(4 * b);
      } else {
        k = rng.nextDouble() < 0.7 ? 1 : 2 + rnd(2);
      }
      k = Math.min(k, rule.length);
      for (int j = 0; j < k; j++) {
        int idx = rnd(rule.length);
        setRule(idx, otherState(rule[idx]));
      }

    } else {

      if (rng.nextDouble() < 0.7) {
        // One cell
        int i = rnd(simW);
        setStart(i, otherState(start[i]));
      } else {
        // A short run of cells set to one state
        int len = Math.min(simW, 2 + rnd(7 + 8 * boost));
        int i0 = rnd(simW);
        int v = rnd(states);
        for (int j = 0; j < len; j++) {
          setStart((i0 + j) % simW, v);
        }
      }
    }
  }

  void setRule(int idx, int v) {
    ruleLogIdx[ruleLogN] = idx;
    ruleLogOld[ruleLogN] = rule[idx];
    ruleLogN++;
    rule[idx] = v;
  }

  void setStart(int i, int v) {
    startLogIdx[startLogN] = i;
    startLogOld[startLogN] = start[i];
    startLogN++;
    start[i] = v;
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
    for (int i = 0; i < n; i++) {
      ruleLogN = 0;
      startLogN = 0;
      mutate();
    }

    resetCurrent();
    temp = T0;
    lastImprove = evals;
    kicks++;
  }

  // Debug: compare the fast evaluation with a full one
  void verify(double e) {

    if (checker == null) checker = new Evaluator();
    double f = checker.fullEvaluate(rule, start);
    boolean gridOk = java.util.Arrays.equals(checker.grid, bulk ? gridB : grid);
    if (!gridOk || Math.abs(f - e) > 1e-6 * Math.max(1, Math.abs(f))) {
      println("VERIFY MISMATCH  grid ok: " + gridOk + "  fast: " + e + "  full: " + f);
    }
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
  tPack = new long[n];
  pixTT = 0;

  for (int p = 0; p < n; p++) {
    int c = targetImg.pixels[p];
    tr[p] = (c >> 16) & 0xFF;
    tg[p] = (c >> 8) & 0xFF;
    tb[p] = c & 0xFF;
    tPack[p] = 1L | ((long) tr[p] << 16) | ((long) tg[p] << 32) | ((long) tb[p] << 48);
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

  scoreIndex = new int[simW * simH];
  java.util.Arrays.fill(scoreIndex, -1);
  for (int y = 0; y < H; y++) {
    for (int x = 0; x < W; x++) {
      scoreIndex[(padTop + y) * simW + padSide + x] = y * W + x;
    }
  }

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
  bTs = new long[nBlocks * 3];

  for (int y = 0; y < H; y++) {
    for (int x = 0; x < W; x++) {
      int p = y * W + x;
      int b = (y / blur) * bw + (x / blur);
      blockOf[p] = b;
      bN[b]++;
      bTs[b * 3] += tr[p];
      bTs[b * 3 + 1] += tg[p];
      bTs[b * 3 + 2] += tb[p];
    }
  }

  // n * |mean|^2 = |sum|^2 / n
  blockTT = 0;
  for (int b = 0; b < nBlocks; b++) {
    double r = bTs[b * 3], g = bTs[b * 3 + 1], bl = bTs[b * 3 + 2];
    blockTT += (r * r + g * g + bl * bl) / bN[b];
  }

  // Group blocks by pixel count
  int[] classOfN = new int[blur * blur + 1];
  java.util.Arrays.fill(classOfN, -1);
  int[] nOfClass = new int[4];
  nClasses = 0;
  blockClass = new int[nBlocks];
  for (int b = 0; b < nBlocks; b++) {
    int n = bN[b];
    if (classOfN[n] < 0) {
      classOfN[n] = nClasses;
      nOfClass[nClasses] = n;
      nClasses++;
    }
    blockClass[b] = classOfN[n];
  }
  classInvN = new double[nClasses];
  for (int m = 0; m < nClasses; m++) classInvN[m] = 1.0 / nOfClass[m];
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
  viewer.fullEvaluate(bestRule, bestStart);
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
      double f = viewer.st.bCnt[b * S + k] / (double) bN[b];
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

  // (read while the climbers run; values may be a moment old)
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

  // Settings must not change while the climbers run
  waitForSearch();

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
