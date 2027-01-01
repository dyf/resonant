// What a cymbal's step (cymbal.wgsl) and a hi-hat's (hihat.wgsl) share, as runtime/src/plate_step.hpp, which has the physics: a dished
// bronze plate, the stick that strikes it, and what the microphone is told.
//
// The displacements are in the workgroup's memory, a window round each plate: $WIN cells, $ROW a row, its first row the grid's row
// $TOP. A thread keeps the rest of what its cells remember in its own variables, and where a cell was a step ago too.

// a thread with no cell left moves this one: a corner, outside every outline, kept at 0. (Left idle it would split a subgroup, and
// NVIDIA's driver 621 then loses the barrier that follows: that subgroup runs a step behind.)
const $IDLE = 2u * $ROW + 2u;

/** One cell of a plate: only what must be remembered, as each thread has several. */
struct $Cell {
  k: u32,                           // where it is in the window ($placeOf: in the buffers)
  before: f32, now: f32, to: f32,   // where it was a step ago, is, and will be
  pull: f32,                        // how far the stretched metal's pull moves it
  lost: f32, late: f32,             // a step ago: what the losses by pitch go by ($lossOf); the bending whose heat has flowed
  curve: f32, curveStep: f32,       // the smooth part of the bending, and what it grows by a step
  weights: u32,                     // where the bending is corrected: two numbers of 16 bits
}
/** Cell n of the plates' list; correctFor: what its bending is corrected for ($correctFor). */
fn $load(n: u32, correctFor: f32) -> $Cell {
  let place = rou[$ix + n]; let metal = select(0.0, 1.0, ro[$fld + place] > 0.0);
  return $Cell($inWindow(n), rw[$st + $NN + place], 0.0, 0.0, 0.0, metal * $lossOf(rw[$cr + n], rw[$cr + $NI + n]), rw[$cr + 2u * $NI + n],
               rw[$cr + 3u * $NI + n], rw[$cr + 4u * $NI + n], $weigh(place, correctFor));
}
fn $idle(k: u32) -> $Cell { return $Cell(k, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0u); }
/** What a cell loses to its pitch, and to its square, is by how much this changes in a step. */
fn $lossOf(lap: f32, bend: f32) -> f32 { return $Q.s1 * lap - $Q.s2 * bend; }
fn $save(cell: $Cell, n: u32) {
  let place = $placeOf(cell.k);
  rw[$st + $NN + place] = cell.before;
  rw[$cr + 2u * $NI + n] = cell.late;
  rw[$cr + 3u * $NI + n] = cell.curve; rw[$cr + 4u * $NI + n] = cell.curveStep;
}

/** The last step's Laplacian and bending. */
fn $saveBend(seen: $Seen, n: u32) { rw[$cr + n] = seen.lap; rw[$cr + $NI + n] = seen.bend; }
/** The picture's glow, each cell's recent peak: every eighth step will do. */
fn $glowOn(cell: $Cell) {
  let two = $Q.glowKept * $Q.glowKept; let four = two * two; let at = $st + 2u * $NN + $placeOf(cell.k);
  rw[at] = max(abs(W[$moved + cell.k]), rw[at] * four * four);
}

/** Which of the window's cells are in the plate, and which are metal (not the ring outside a free rim): a bit each. */
fn $layMasks(li: u32) {
  if (li >= ($WIN + 31u) / 32u) { return; }
  var inside = 0u; var metal = 0u;
  for (var i = 0u; i < 32u; i++) {
    let k = li * 32u + i;
    if (k >= $WIN) { break; }
    if (ro[$psi + $placeOf(k)] > 0.0) { inside |= 1u << i; }
    if (ro[$fld + $placeOf(k)] > 0.0) { metal |= 1u << i; }
  }
  W[$inside + li] = bitcast<f32>(inside);
  W[$metal + li] = bitcast<f32>(metal);
}
fn $bitOf(mask: u32, k: u32) -> u32 { return (bitcast<u32>(W[mask + k / 32u]) >> (k % 32u)) & 1u; }
/** Bits 0-4: whether cell k, and those right, left, up and down of it, are metal; 5-8: whether those four are in the plate. */
fn $edgesOf(k: u32) -> u32 {
  return $bitOf($metal, k) | ($bitOf($metal, k + 1u) << 1u) | ($bitOf($metal, k - 1u) << 2u) |
         ($bitOf($metal, k + $ROW) << 3u) | ($bitOf($metal, k - $ROW) << 4u) |
         ($bitOf($inside, k + 1u) << 5u) | ($bitOf($inside, k - 1u) << 6u) |
         ($bitOf($inside, k + $ROW) << 7u) | ($bitOf($inside, k - $ROW) << 8u);
}
fn $edge(edges: u32, bit: u32) -> f32 { return f32((edges >> bit) & 1u); }

// ---- bending ----

/** The displacements round a cell: c its own; l, r, d, t beside it, and two together at the corners; two cells off, ll and so on. */
struct $Near { c: f32, l: f32, r: f32, d: f32, t: f32, ll: f32, rr: f32, dd: f32, tt: f32, lt: f32, ld: f32, rt: f32, rd: f32 }
fn $near(k: u32) -> $Near {
  return $Near(W[k], W[k - 1u], W[k + 1u], W[k - $ROW], W[k + $ROW], W[k - 2u], W[k + 2u], W[k - 2u * $ROW], W[k + 2u * $ROW],
               W[k + $ROW - 1u], W[k - $ROW - 1u], W[k + $ROW + 1u], W[k - $ROW + 1u]);
}

/** The Laplacian. */
fn $lapOf(u: $Near) -> f32 { return u.l + u.r + u.d + u.t - 4.0 * u.c; }
/** The force of the plate's bending: a free rim's (plate_step.hpp Moments). The moments that bend it, across at the cell and either side
 * of it, along at the cell, above and below; the one that twists it at the cell's four corners, where gpu.cpp has worked out how stiff
 * it is. */
fn $bentAt(u: $Near, place: u32) -> f32 {
  let k = $fld + place; let twisty = $fld + $FIELDS * $NN + place;
  let c = 2.0 * u.c; let xx = u.l + u.r - c; let yy = u.d + u.t - c;
  let left = ro[k - 1u] * ((u.ll + u.c - 2.0 * u.l) + 0.3 * (u.lt + u.ld - 2.0 * u.l));
  let right = ro[k + 1u] * ((u.rr + u.c - 2.0 * u.r) + 0.3 * (u.rt + u.rd - 2.0 * u.r));
  let down = ro[k - $G] * ((u.dd + u.c - 2.0 * u.d) + 0.3 * (u.ld + u.rd - 2.0 * u.d));
  let up = ro[k + $G] * ((u.tt + u.c - 2.0 * u.t) + 0.3 * (u.lt + u.rt - 2.0 * u.t));
  let twist = ro[twisty] * ((u.rt - u.t) - (u.r - u.c)) - ro[twisty - 1u] * ((u.t - u.lt) - (u.c - u.l)) -
              ro[twisty - $G] * ((u.r - u.c) - (u.rd - u.d)) + ro[twisty - $G - 1u] * ((u.c - u.l) - (u.d - u.ld));
  return left + right + down + up - 2.6 * ro[k] * (xx + yy) + twist;
}

// Where the step is too long for that, the bending is corrected (plate_step.hpp Corrected): the displacements go through a small
// stencil before it, and what comes out through the same stencil after. A cell's neighbours have their part in each, so it takes the
// threads three turns. In the first a cell goes through the stencil, into $through. In the second it is bent, by its neighbours
// there. In the third its force goes out for its neighbours, by its two weights: over $through what those beside it take, over the
// displacements what those at its corners do (each thread keeps its own cells' displacements). Then each takes its neighbours'.

/** The mu2 that a batch's weights are for; 0: the plain bending will do. */
fn $correctFor() -> f32 {
  let stiffest = $Q.mu2 + max(0.0, $Q.mu2_step * f32($Q.steps));
  return select(0.0, stiffest, $CORRECTS == 1u && stiffest > PLAIN_MOST * PLAIN_MOST);
}
/** A cell's weights: by the stiffest of the cells round it. */
fn $weigh(place: u32, mu2: f32) -> u32 {
  if ($CORRECTS == 0u || mu2 <= 0.0) { return 0u; }
  let k = $fld + place;
  if (ro[k] <= 0.0) { return 0u; }
  let D = max(max(max(ro[k], max(ro[k - 1u], ro[k + 1u])), max(ro[k - $G - 1u], max(ro[k - $G], ro[k - $G + 1u]))),
              max(ro[k + $G - 1u], max(ro[k + $G], ro[k + $G + 1u])));
  let at = min(sqrt(mu2 * D) / WEIGHT_STEP, 31.999); let i = u32(at);
  return pack2x16float(mix(WEIGHTS[i], WEIGHTS[i + 1u], at - f32(i)));
}
/** Through the stencil, by these weights. */
fn $stencil(u: $Near, packed: u32) -> f32 {
  let weights = unpack2x16float(packed);
  let across = (u.l - u.c) + (u.r - u.c); let along = (u.d - u.c) + (u.t - u.c);
  let cross = ((u.ld - u.d) + (u.rd - u.d)) + ((u.lt - u.t) + (u.rt - u.t)) - 2.0 * across;
  return u.c - weights.x * (across + along) + weights.y * cross;
}
/** Its force, for its neighbours. */
fn $sendForce(cell: $Cell, bend: f32) {
  let weights = unpack2x16float(cell.weights); let corner = weights.y * bend;
  W[$through + cell.k] = weights.x * bend + 2.0 * corner;
  W[$moved + cell.k] = corner;
}
/** Its force, with its neighbours': back through the stencil. */
fn $takeForces(cell: $Cell, bend: f32) -> f32 {
  let k = $through + cell.k; let c = $moved + cell.k;
  return bend + 4.0 * (W[k] - W[c]) - ((W[k - 1u] + W[k + 1u]) + (W[k - $ROW] + W[k + $ROW])) +
         ((W[c - $ROW - 1u] + W[c - $ROW + 1u]) + (W[c + $ROW - 1u] + W[c + $ROW + 1u]));
}
/** Before a batch whose weights are new: the metal is moved to where they see the bend that the old ones saw, or its shortest waves
 * would ring with what nobody put in (plate_step.hpp correct). */
fn $correct(li: u32, was: f32, to: f32) {
  for (var ago = 0u; ago < 2u; ago++) {   // where the cells are, then where they were a step ago
    var place: array<u32, $CELLS>; var at: array<u32, $CELLS>; var bent: array<f32, $CELLS>; var is: array<f32, $CELLS>; var weights: array<u32, $CELLS>;
    for (var m = 0u; m < $CELLS; m++) {
      let n = li + m * $WG;
      if (n < $NI) {
        place[m] = rou[$ix + n]; at[m] = $through + $inWindow(n); weights[m] = $weigh(place[m], to);
        is[m] = rw[$st + ago * $NN + place[m]];
        W[at[m]] = is[m];
      }
    }
    workgroupBarrier();
    for (var m = 0u; m < $CELLS; m++) { if (li + m * $WG < $NI) { bent[m] = $stencil($near(at[m]), $weigh(place[m], was)); } }
    for (var turn = 0u; turn < 24u; turn++) {
      for (var m = 0u; m < $CELLS; m++) { if (li + m * $WG < $NI) { is[m] += bent[m] - $stencil($near(at[m]), weights[m]); } }
      workgroupBarrier();
      for (var m = 0u; m < $CELLS; m++) { if (li + m * $WG < $NI) { W[at[m]] = is[m]; } }
      workgroupBarrier();
    }
    for (var m = 0u; m < $CELLS; m++) { if (li + m * $WG < $NI) { rw[$st + ago * $NN + place[m]] = is[m]; } }
    workgroupBarrier();
  }
}
/** What the last batch's bending was corrected for (below 0: there was none), for every thread. */
fn $wasCorrectedFor(li: u32) -> f32 {
  if (li == 0u) { W[$flag] = rw[$st + 3u * $NN + 1u]; }
  return workgroupUniformLoad(&W[$flag]);
}

/** What a cell sees of its neighbours in a step: the Laplacian, the bending, how the stretched metal pulls ($stretchAt). */
struct $Seen { lap: f32, bend: f32, stretch: vec2f }
/** The first turn. */
fn $see(cell: ptr<function, $Cell>, u: $Near, edges: u32, corrected: bool) -> $Seen {
  var seen = $Seen($lapOf(u), 0.0, $stretchAt(u, edges));
  (*cell).now = u.c;
  if (corrected) { W[$through + (*cell).k] = $stencil(u, (*cell).weights); }
  else { seen.bend = $bentAt(u, $placeOf((*cell).k)); }
  return seen;
}

/** What the metal itself does to a cell in step s, and what it remembers of it. */
fn $metalForce(cell: ptr<function, $Cell>, b: $Seen, edges: u32, s: u32) -> f32 {
  let mu2 = $Q.mu2 + $Q.mu2_step * f32(s);
  let lost = $edge(edges, 0u) * $lossOf(b.lap, b.bend);   // (the ring outside the rim loses nothing by pitch)
  let force = -mu2 * b.bend - $Q.hd * (b.bend - (*cell).late) + (lost - (*cell).lost) - $Q.sh * ((*cell).now - (*cell).curve);
  (*cell).curve += (*cell).curveStep;
  (*cell).late += $Q.hr * (b.bend - (*cell).late);
  (*cell).lost = lost;
  return force;
}

/** The step's end: the cell goes where it was sent, less what the stretching takes back of it. */
fn $settle(cell: ptr<function, $Cell>, back: f32, idle: u32) {
  let k = (*cell).k; let to = select((*cell).to - (*cell).pull * back, 0.0, k == idle);
  (*cell).before = (*cell).now;
  W[$moved + k] = to;
}

// ---- stretching ----

/** Half the square of a slope, where there is metal. */
fn $halfSquare(slope: vec2f, metal: f32) -> f32 { return metal * 0.5 * dot(slope, slope); }
/** How a stretched plate pulls on a cell, for a strength of 1; and the square of its own q, which the energy adds up. */
fn $stretchAt(u: $Near, edges: u32) -> vec2f {
  let here = 0.5 * vec2f(u.r - u.l, u.t - u.d);
  let right = 0.5 * vec2f(u.rr - u.c, u.rt - u.rd); let left = 0.5 * vec2f(u.c - u.ll, u.lt - u.ld);
  let up = 0.5 * vec2f(u.rt - u.lt, u.tt - u.c); let down = 0.5 * vec2f(u.rd - u.ld, u.c - u.dd);
  let across = $halfSquare(right, $edge(edges, 1u)) * right.x - $halfSquare(left, $edge(edges, 2u)) * left.x;
  let along = $halfSquare(up, $edge(edges, 3u)) * up.y - $halfSquare(down, $edge(edges, 4u)) * down.y;
  let q = $halfSquare(here, $edge(edges, 0u));
  return vec2f(0.5 * across + 0.5 * along, q * q);
}

/** A plate's: r, and its cells' q^2 added up (a step behind: this step's is not there yet). */
struct $Stretch { r: f32, square: f32 }
/** Before the cells move: how hard the metal pulls. fresh: its strength is new, and r starts from the energy. */
fn $stretchPull(plate: ptr<function, $Stretch>, fresh: bool) -> f32 {
  let goal = sqrt(2.0 * (0.5 * $Q.vk * (*plate).square + 1e-12));
  (*plate).r = min(select((*plate).r, goal, fresh), 2.0 * goal);
  return -$Q.vk / goal;
}
/** After: sums, of g.x, g.g and q^2 over its cells; what the stretching takes back of g. */
fn $stretchBack(plate: ptr<function, $Stretch>, sums: vec3f) -> f32 {
  let r = (*plate).r; let along = sums.x - r * sums.y; let beta = along / (4.0 + sums.y);
  (*plate).r = max(0.0, r + 0.5 * (along - beta * sums.y));
  (*plate).square = sums.z;
  return r + beta;
}

// ---- the curve ----
//
// The smooth shapes are the powers of z, a cell's place as a complex number: Re z^n and Im z^n, n to 10.

const $SHAPES = 21u;
/** A cell, or a pair of them: its place, a power of it, where it is; then the sums of the shapes there, added up from the highest power. */
struct $Turn { z: vec2f, power: vec2f, moved: $Each, re: $Each, im: $Each }
fn $turnAt(k: u32) -> $Turn {
  let middle = 0.5 * vec2f(f32($ROW), f32($WIN / $ROW));
  let z = (vec2f(f32(k % $ROW), f32(k / $ROW)) + 0.5 - middle) / (0.43 * f32($ROW));
  return $Turn(z, vec2f(1.0, 0.0), $movedAt(k), $Each(), $Each());
}
/** Its share of how much of the power's two shapes there is; then on to the next power. */
fn $shareOf(turn: ptr<function, $Turn>) -> $Pair {
  let p = (*turn).power; let z = (*turn).z;
  (*turn).power = vec2f(p.x * z.x - p.y * z.y, p.x * z.y + p.y * z.x);
  return $pairOf(p, (*turn).moved);
}
/** Adds power n's shapes, `amount` of them: from the highest n down. */
fn $addPower(turn: ptr<function, $Turn>, n: u32) {
  let z = (*turn).z; let re = (*turn).re + $amount(2u * n - 1u); let im = (*turn).im - $amount(2u * n);
  (*turn).re = re * z.x - im * z.y;
  (*turn).im = re * z.y + im * z.x;
}

/** The shapes are not at right angles: from how the plates' cells lie along each, how much of each there is. steady: how much of the
 * curve's spring still holds a plate's bobbing and rocking. Returns 1 / steps, those since the last time; 0 if there was none. */
fn $amounts(id: Thread, steady: f32, steps: f32) -> f32 {
  let li = id.li;
  $shapeTotals(id);
  workgroupBarrier();
  var is = 0.0;
  if (li < $PLATES * $SHAPES) {
    let shape = li % $SHAPES; let plate = li - shape; let row = $psi + $NN + $ROOM + 4u * $E * $E + 8192u + 2816u + shape * $SHAPES;
    // (all asked for before any is used: one at a time, the thread would wait for each)
    let a = vec4f(ro[row], ro[row + 1u], ro[row + 2u], ro[row + 3u]); let b = vec4f(ro[row + 4u], ro[row + 5u], ro[row + 6u], ro[row + 7u]);
    let c = vec4f(ro[row + 8u], ro[row + 9u], ro[row + 10u], ro[row + 11u]); let d = vec4f(ro[row + 12u], ro[row + 13u], ro[row + 14u], ro[row + 15u]);
    let e = vec4f(ro[row + 16u], ro[row + 17u], ro[row + 18u], ro[row + 19u]); let f = ro[row + 20u];
    let to = $shape + plate;
    is = dot(a, $four(to)) + dot(b, $four(to + 4u)) + dot(c, $four(to + 8u)) + dot(d, $four(to + 12u)) + dot(e, $four(to + 16u)) + f * W[to + 20u];
    if (shape < 3u) { is *= 1.0 - steady; }   // (the first three: up and down, and rocking either way)
  }
  workgroupBarrier();
  if (li < $PLATES * $SHAPES) { W[$shape + li] = is; }
  if (li == 0u) { W[$known] = W[$stick + KNOWN]; W[$stick + KNOWN] = 1.0; }
  workgroupBarrier();
  return W[$known] / steps;
}
fn $four(at: u32) -> vec4f { return vec4f(W[at], W[at + 1u], W[at + 2u], W[at + 3u]); }
/** Samples from one working out of the smooth part to the next: it changes slowly, and at one long step to a sample every fourth will do. */
fn $curveEvery(correctFor: f32) -> u32 { return select(1u, 4u, correctFor > 0.0); }
/** The sample this batch begins at, by the microphone's ring: the same answer for every thread. ($landSticks has the word.) */
fn $firstSample() -> u32 { return u32(workgroupUniformLoad(&W[$stick + RING_ROW])); }
/** The smooth part of the bending is now `is`; it grows as it did over the last `steps`. */
fn $follow(cell: ptr<function, $Cell>, is: f32, grow: f32, steps: f32) {
  (*cell).curveStep = (is - ((*cell).curve - steps * (*cell).curveStep)) * grow;
  (*cell).curve = is;
}

// ---- the stick ----
//
// The words kept, in the voice's state behind the cells: each stick's place, speed, shapes' bends and
// their speeds; what the sticks picked up left ringing; the microphone's (ear.wgsl); 1 once the curve has been followed.

/** The stick's steps to one of the plate's: a hard stroke's contact is so stiff that at one or two steps a sample the few cells under the
 * tip would run away with it (plate_step.hpp stickSteps). */
fn $finer() -> u32 { return select(select(1u, 2u, $Q.dt > 1.0 / 130000.0), 4u, $Q.dt > 1.0 / 60000.0); }
/** From each hit's step on: how hard the sticks press the cells under them. */
fn $landSticks() {
  let dt = $Q.dt / f32($finer());
  for (var i = 0u; i < STICK_WORDS; i++) { W[$stick + i] = rw[$st + 3u * $NN + 8u + i]; }
  for (var m = 0u; m < STICK_SHAPES; m++) {
    let w = sine(3.14159265 * STICK_HZ[m] * dt); let x = 2.0 * dt * (6.9 / $HAND + 0.0513964558 * STICK_HZ[m]);
    W[$wood + 3u * m] = 4.0 * w * w;
    W[$wood + 3u * m + 1u] = 1.0 - x * (1.0 - x * (0.5 - x * 0.16666667));   // e^-x: x is small
    W[$wood + 3u * m + 2u] = STICK_TIP[m] / ($Q.stm * 5.2078);
  }
  for (var h = 0u; h < 4u; h++) {   // each tip's weight on the cells round it: a row's factors, a column's
    let hit = $Q.hit[h]; let foot = $foot + 4u * h; let weight = $weight + 34u * h;
    W[foot + 3u] = 0.0;
    if ($Q.time[h].start + $Q.time[h].last <= 0.0) { continue; }   // (it is over)
    let centre = hit.at - vec2f(0.0, f32($TOP)); let reach = u32(min(4.0 * hit.width + 1.0, 8.0)); let edge = f32(reach) + 1.0;
    let from0 = vec2u(clamp(centre, vec2f(edge), vec2f(f32($ROW) - edge - 1.0))) - reach; let n = 2u * reach + 1u;
    for (var i = 0u; i < n; i++) {
      let d = vec2f(from0 + i) + 0.5 - centre;
      W[weight + i] = expo(-d.x * d.x / (2.0 * hit.width * hit.width));
      W[weight + 17u + i] = expo(-d.y * d.y / (2.0 * hit.width * hit.width));
    }
    var sum = 0.0; var square = 0.0; var before = 0.0;
    for (var j = 0u; j < n; j++) {
      for (var i = 0u; i < n; i++) {
        let k = (from0.y + j) * $ROW + from0.x + i; let w = f32($bitOf($inside, k)) * W[weight + i] * W[weight + 17u + j];
        sum += w; square += w * w;
        if ($finer() > 1u) { before += w * rw[$st + $NN + $placeOf(k)]; }
      }
    }
    W[foot] = f32(from0.x); W[foot + 1u] = f32(from0.y); W[foot + 2u] = f32(n); W[foot + 3u] = sum;
    if (sum > 0.0) { W[$gives + h] = square / (sum * sum); W[$was + h] = before / sum; }
  }
}
/** Where the plate is under tip h. */
fn $under(h: u32) -> f32 {
  let foot = $foot + 4u * h; let weight = $weight + 34u * h; let x = u32(W[foot]); let y = u32(W[foot + 1u]); let n = u32(W[foot + 2u]);
  var all = 0.0;
  for (var j = 0u; j < n; j++) {
    var row = 0.0;
    for (var i = 0u; i < n; i++) { row += W[weight + i] * W[$moved + (y + j) * $ROW + x + i]; }   // (outside the plate it is 0)
    all += W[weight + 17u + j] * row;
  }
  return all / W[foot + 3u];
}
/** The sticks that may touch, through step s: in shorter steps than the plate, if that takes a long one, which meanwhile moves on under the tip as it was
 * going, and gives way to the push. */
fn $moveSticks(s: u32) {
  let finer = $finer(); let each = 1.0 / f32(finer);   // (speeds: by the shorter step, and back)
  for (var h = 0u; h < 4u; h++) {
    let since = f32(s) - $Q.time[h].start; let stick = $stick + 24u * h;
    W[$press + h] = 0.0;
    if (finer > 1u && since >= -1.0 && since < 0.0 && W[$foot + 4u * h + 3u] > 0.0) { W[$was + h] = $under(h); }
    if (!$touches(h, s) || W[$foot + 4u * h + 3u] <= 0.0) { continue; }
    if (since < 1.0) {   // it lands: one that still rang here stops, and is heard as if it kept its speed, or it would click
      for (var m = 0u; m < STICK_SHAPES; m++) { W[$stick + LEFT + m] += W[stick + SWING + m] / (48000.0 * $Q.dt); }
      for (var i = 0u; i < 24u; i++) { W[stick + i] = 0.0; }
      W[stick + 1u] = $Q.hit[h].force * $Q.stv;
    }
    var plate = $under(h); var moving = 0.0; var gives = 0.0; var into = 0.0; var force = 0.0;
    var place = W[stick]; var speed = W[stick + 1u] * each;
    if (finer > 1u) { moving = (plate - W[$was + h]) * each; W[$was + h] = plate; gives = W[$gives + h]; }
    if (since < 1.0) { place = -plate; }   // it meets the plate however far that has swung
    var bends = array<f32, 11>(); var swings = array<f32, 11>();
    for (var m = 0u; m < STICK_SHAPES; m++) { bends[m] = W[stick + BEND + m]; into += bends[m]; swings[m] = W[stick + SWING + m] * each; }
    for (var n = 0u; n < finer; n++) {
      var push = 0.0; let deep = plate + place + into;
      if (deep > 0.0) { push = $Q.stk * each * each * deep * sqrt(deep); }
      speed -= push / $Q.stm;
      place += speed;
      moving -= push * gives;
      plate += moving;
      into = 0.0;
      for (var m = 0u; m < STICK_SHAPES; m++) {
        swings[m] = (swings[m] - W[$wood + 3u * m] * bends[m] - push * W[$wood + 3u * m + 2u]) * W[$wood + 3u * m + 1u];
        bends[m] += swings[m];
        into += bends[m];
      }
      force += push * f32(finer);
    }
    W[stick] = place; W[stick + 1u] = speed * f32(finer);
    for (var m = 0u; m < STICK_SHAPES; m++) { W[stick + BEND + m] = bends[m]; W[stick + SWING + m] = swings[m] * f32(finer); }
    W[$press + h] = force / W[$foot + 4u * h + 3u];
  }
}
/** Whether stick h may touch in step s. */
fn $touches(h: u32, s: u32) -> bool {
  let since = f32(s) - $Q.time[h].start;
  return since >= 0.0 && since < min($Q.time[h].last, STICK_CONTACT / $Q.dt);
}
/** Shape m of the sticks that only ring on, through step s. */
fn $ringOn(m: u32, s: u32) {
  let finer = $finer(); let each = 1.0 / f32(finer);
  for (var h = 0u; h < 4u; h++) {
    let since = f32(s) - $Q.time[h].start; let stick = $stick + 24u * h;
    if (since < 0.0 || since >= $Q.time[h].last || $touches(h, s)) { continue; }
    var bend = W[stick + BEND + m]; var swing = W[stick + SWING + m] * each;
    for (var n = 0u; n < finer; n++) {
      swing = (swing - W[$wood + 3u * m] * bend) * W[$wood + 3u * m + 1u];
      bend += swing;
    }
    W[stick + BEND + m] = bend; W[stick + SWING + m] = swing * f32(finer);
  }
}
/** How hard each stick presses in step s: the first thread's work. (Those that only ring on, a thread a shape.) The threads wait for
 * it only while one may touch, which all of them can tell. */
fn $strokes(li: u32, s: u32) -> vec4f {
  if (li == 0u) { $moveSticks(s); }
  if (li < STICK_SHAPES) { $ringOn(li, s); }
  if (!($touches(0u, s) || $touches(1u, s) || $touches(2u, s) || $touches(3u, s))) { return vec4f(0.0); }
  workgroupBarrier();
  let hits = $four($press);
  workgroupBarrier();
  return hits;
}
/** The stick's speeds for the microphone, `made` samples into the batch: its shapes', in a ring behind the plate's. A thread for each. */
fn $hearSticks(m: u32, made: u32) {
  let row = u32(rw[$st + 3u * $NN + 115u]) + made; let silent = made == 0u && rw[$st + 3u * $NN + 116u] == 0.0;
  var swing = 0.0;
  for (var h = 0u; h < 4u; h++) { swing += W[$stick + 24u * h + SWING + m]; }
  swing /= 48000.0 * $Q.dt;
  if (silent) { W[$stick + LEFT + m] = -swing; }   // (it hears a change: from silence, none yet)
  rw[$cp + 2048u * $HEARD + 16384u + 1664u + (row & 2047u) * STICK_SHAPES + m] = swing + W[$stick + LEFT + m];
}
/** The row of the speeds' ring this sample goes to. */
fn $ringRow(made: u32) -> u32 { return $cp + ((u32(rw[$st + 3u * $NN + 115u]) + made) & 2047u) * $HEARD; }

/** Whether the strength of the stretching is not the one r was left with: the same answer for every thread. */
fn $strengthIsNew(li: u32) -> bool {
  if (li == 0u) { W[$flag] = bitcast<f32>(select(0u, 1u, rw[$st + 3u * $NN + 2u] != $Q.vk)); }
  return bitcast<u32>(workgroupUniformLoad(&W[$flag])) == 1u;
}
/** Plate p's stretching, from batch to batch. */
fn $loadStretch(p: u32) -> $Stretch { let at = $st + 3u * $NN + 4u * p; return $Stretch(rw[at], rw[at + 3u]); }
fn $saveCorrectedFor(mu2: f32) { rw[$st + 3u * $NN + 1u] = mu2; }
fn $saveStretch(plate: $Stretch, p: u32) { let at = $st + 3u * $NN + 4u * p; rw[at] = plate.r; rw[at + 2u] = $Q.vk; rw[at + 3u] = plate.square; }
