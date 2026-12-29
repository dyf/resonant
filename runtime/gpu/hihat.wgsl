// A hi-hat's step: two cymbals face to face (plate.wgsl), the air between them, and where they touch (runtime/src/hihat_step.cpp has
// the physics). A thread moves pairs of facing cells. In the buffers the plates are side by side, the bottom one half a grid to the
// right; in the workgroup's memory its window follows the top one's.

struct $In {   // HihatIn
  hit: array<Hit, 4>, time: array<Time, 4>, steps: u32, K: u32, mic: u32, seed: u32, fx: f32, fy: f32, fdamp: f32, frad: f32,
  press0: f32, press1: f32, rub0: f32, rub1: f32, glowKept: f32, rod: f32, rodSpeed: f32, rodTo: f32, rodRate: f32, dt: f32,
  mu2: f32, s0: f32, s1: f32, s2: f32, vk: f32, rk: f32, hd: f32, hr: f32, stm: f32, stk: f32, stv: f32, eh: f32, er: f32, es: f32, sh: f32,
  fk: f32, fr: f32, sc: f32, ck: f32, cv: f32, cf: f32, ax: f32, al: f32, af: f32, ab: f32, mu2_step: f32,
}
const $HAND = 0.04;                // s: how soon the hand stops the stick's ring: held firmly
const $MM = 0.14;                  // displacement a millimetre
const $METRES = 1e-3 / $MM;        // metres a unit of displacement
const $MEET = 6.0 * $MM;           // cells further apart at rest than this never touch

// what plate.wgsl keeps for each plate: the top one's, the bottom one's
alias $Each = vec2f;
alias $Pair = vec4f;
fn $movedAt(k: u32) -> $Each { return vec2f(W[$moved + k], W[$moved + $WIN + k]); }
fn $pairOf(p: vec2f, moved: $Each) -> $Pair { return vec4f(p * moved.x, p * moved.y); }
fn $amount(shape: u32) -> $Each { return vec2f(W[$shape + shape], W[$shape + $SHAPES + shape]); }

/** The rod: where it is from where the cymbals first meet, and how fast it moves and speeds up, a step. */
struct $Rod { place: f32, speed: f32, acceleration: f32 }
fn $rodAt(s: u32) -> $Rod {
  let t = f32(s) * $Q.dt; let w = $Q.rodRate; let a = $Q.rod - $Q.rodTo; let b = $Q.rodSpeed + w * a;
  let left = expo(-w * t); let way = a + b * t;
  return $Rod($Q.rodTo + way * left, left * (b - w * way) * $Q.dt, left * (w * w * way - 2.0 * w * b) * $Q.dt * $Q.dt);
}

/** Where the window's cell k is in the buffers: the bottom cymbal's window follows the top one's. */
fn $placeOf(k: u32) -> u32 { let n = k % $WIN; return (n / $ROW + $TOP) * $G + n % $ROW + k / $WIN * $E; }

// ---- the air ----

const $VISCOSITY = 1.8e-5;         // Pa s
const $DENSITY = 1.2;              // kg / m^3
const $AIR_STIFF = 1.42e5;         // Pa: the density times the speed of sound squared
const $NARROWEST = 2e-5;           // m: no gap is taken narrower
const $VACUUM = -9e4;              // Pa: nor the pressure lower

/** The air at a pair of cells: the gaps at rest, here and beside it; the pressure; its speed through the four faces; what leaves at
 * the rim. */
struct $Air { gap: f32, gapR: f32, gapL: f32, gapT: f32, gapD: f32, press: f32, right: f32, left: f32, up: f32, down: f32, blown: f32 }
/** Where the pressure at cell k is in the workgroup's memory. It is kept for the middle of the window alone: $CROP cells less all
 * round, $AIR_ROW a row. */
fn $airOf(k: u32) -> u32 { return $air + (k / $ROW - $CROP) * $AIR_ROW + (k % $ROW - $CROP); }
fn $loadAir(n: u32, k: u32) -> $Air {
  if (n >= $N) { return $Air(1e9, 1e9, 1e9, 1e9, 1e9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0); }
  let gap = $fld + 3u * $NN + $placeOf(k); let c = $cr + n;
  return $Air(ro[gap], ro[gap + 1u], ro[gap - 1u], ro[gap + $G], ro[gap - $G], rw[c + 6u * $NI], rw[c + 8u * $NI], rw[c + 7u * $NI],
              rw[c + 10u * $NI], rw[c + 9u * $NI], rw[c + 11u * $NI]);
}
fn $saveAir(air: $Air, n: u32) {
  let c = $cr + n;
  rw[c + 6u * $NI] = air.press; rw[c + 7u * $NI] = air.left; rw[c + 8u * $NI] = air.right; rw[c + 9u * $NI] = air.down;
  rw[c + 10u * $NI] = air.up; rw[c + 11u * $NI] = air.blown;
}

/** How wide the gap is, in metres: at rest, the rod's place more, and how far the plates have parted. */
fn $gapNow(rest: f32, rod: f32, parted: f32) -> f32 { return max((rest + rod + parted) * $METRES, $NARROWEST); }
/** Through a cell's face to the next one (beyond: 1 if that is in the cymbal), where the pressure is `rise` higher: the speed, and
 * the gap there. */
fn $through(beyond: f32, gap: f32, gapNext: f32, rise: f32, speed: f32) -> vec2f {
  let within = beyond > 0.0;
  let width = select(gap, 0.5 * (gap + gapNext), within);
  let driven = speed - rise * ($Q.dt / ($DENSITY * select(0.5 * $Q.ax + $Q.al, $Q.ax, within)));
  let jet = (1.0 - beyond) * (0.5 * $Q.dt / (0.5 * $Q.ax + $Q.al)) * abs(speed);
  return vec2f(driven / (1.0 + $Q.dt * (12.0 * $VISCOSITY / $DENSITY) / (width * width) + jet), width);
}
/** A step of the air at a pair of cells, `parted` faster than a step ago by `opens`. */
fn $blow(air: ptr<function, $Air>, at: u32, edges: u32, top: $Near, low: $Near, opens: f32, rod: f32, idle: bool, sampleEnds: bool) {
  let p = (*air).press; let gap = $gapNow((*air).gap, rod, top.c - low.c);
  // (past the kept part's edge an index comes round to the other rim: what is outside counts as 0)
  let r = $edge(edges, 5u); let l = $edge(edges, 6u); let t = $edge(edges, 7u); let d = $edge(edges, 8u);
  let right = $through(r, gap, $gapNow((*air).gapR, rod, top.r - low.r), r * W[at + 1u] - p, (*air).right);
  let left = $through(l, gap, $gapNow((*air).gapL, rod, top.l - low.l), p - l * W[at - 1u], (*air).left);
  let up = $through(t, gap, $gapNow((*air).gapT, rod, top.t - low.t), t * W[at + $AIR_ROW] - p, (*air).up);
  let down = $through(d, gap, $gapNow((*air).gapD, rod, top.d - low.d), p - d * W[at - $AIR_ROW], (*air).down);
  let flow = vec4f(right.x * right.y, left.x * left.y, up.x * up.y, down.x * down.y);
  let leaves = (flow.x - flow.y + flow.z - flow.w) * (1.0 / $Q.ax);
  let here = select(1.0, 0.0, idle);
  (*air).right = right.x; (*air).left = left.x; (*air).up = up.x; (*air).down = down.x;
  (*air).press = here * max(p - $Q.dt * $AIR_STIFF / gap * (leaves + opens * ($METRES / $Q.dt)), $VACUUM);
  if (sampleEnds) { (*air).blown = $Q.ab * here * ((1.0 - r) * flow.x - (1.0 - l) * flow.y + (1.0 - t) * flow.z - (1.0 - d) * flow.w); }
}

// ---- touching ----

/** The force between two cells that would overlap by d0 after the step if they did not feel each other, and overlap by d now
 * (hihat_step.cpp touchForce). */
fn $touchForce(d0: f32, d: f32, moves: f32) -> f32 {
  if (d0 <= 0.0 || $Q.ck * d0 * sqrt(d0) + $Q.cv * (d0 - d) <= 0.0) { return 0.0; }
  var x = d0;
  for (var n = 0u; n < 4u; n++) {
    let root = sqrt(x); let push = $Q.ck * x * root + $Q.cv * (x - d); let on = select(0.0, moves, push > 0.0);
    x = max(x - (x - d0 + on * push) / (1.0 + on * ($Q.ck * 1.5 * root + $Q.cv)), 0.0);
  }
  return max((d0 - x) / moves, 0.0);
}

// ---- the cymbals ----

/** What a step is the same in for every cell. */
struct $Step { s: u32, hits: vec4f, finger: bool, fingerForce: f32, rod: $Rod, sampleEnds: bool, pullTop: f32, pullLow: f32 }

/** Sends one cymbal's cell on its way. x: how far a push moves it; y, z: what it adds to two of its plate's sums. felt: of the top
 * one, what the clutch's felts still push back with. push: the air's. */
fn $move(cell: ptr<function, $Cell>, felt: ptr<function, f32>, isTop: bool, u: $Near, edges: u32, step: $Step, push: f32, pulls: f32) -> vec3f {
  let place = $placeOf((*cell).k); let clamp = ro[$fld + 2u * $NN + place]; let moved = u.c - (*cell).before;
  var touch = $Touch(0.0, 0.0);
  if (step.finger || any(step.hits != vec4f(0.0))) { touch = $touchAt(place, step.hits, step.finger, step.fingerForce); }
  // pressed together, the pair stops sooner: not until the rod is down to where the rims meet, fully from half a millimetre below
  let pressed = $Q.sc * saturate(-step.rod.place / (0.5 * $MM));
  let loss = $Q.s0 + touch.damps + pressed; let yields = 1.0 / (1.0 + loss);
  var moves = (1.0 - loss) * moved + $metalForce(cell, u, step.s);
  if (isTop) {   // its middle is on the clutch's felts, which spring back at once and, some of it, a little late
    *felt = $Q.fr * (*felt + $Q.fk * clamp * moved);
    moves -= $Q.rk * clamp * u.c + *felt;
  }
  let cup = !isTop && clamp > 0.5;   // the bottom one's is held fast
  let stretch = $stretchAt(u, edges);
  let pull = pulls * stretch.x; let give = select(yields, 0.0, cup);   // (how far a push moves it)
  // (one push after the other: added up first, the rounding, alike in all the cells of a plate that moves as one, carried the top one
  // five times as far from where the CPU has it)
  (*cell).to = select(u.c + moves * yields - touch.push - select(0.0, step.rod.acceleration, isTop) + push, 0.0, cup);
  (*cell).pull = pull;
  return vec3f(give, give * pull * pull, stretch.y);
}

/** Sends a pair of cells on its way; what each adds to its plate's sums for the stretching. */
fn $movePair(top: ptr<function, $Cell>, low: ptr<function, $Cell>, air: ptr<function, $Air>, felt: ptr<function, f32>, edges: u32, step: $Step) -> mat2x3f {
  let a = $near((*top).k); let b = $near((*low).k); let idle = (*top).k == $IDLE;
  $blow(air, $airOf((*top).k), edges, a, b, (a.c - (*top).before) - (b.c - (*low).before) + step.rod.speed, step.rod.place, idle, step.sampleEnds);
  let push = $Q.af * (*air).press;
  var none = 0.0;
  let ofTop = $move(top, felt, true, a, edges, step, push, step.pullTop);
  let ofLow = $move(low, &none, false, b, edges, step, -push, step.pullLow);
  if (idle) { (*top).to = 0.0; (*low).to = 0.0; }
  if ((*air).gap < $MEET) {
    let gap = (*air).gap + step.rod.place; let yields = 1.0 / (1.0 + $Q.s0);   // how far a push moves a cell (its finger's damping left out)
    let force = $touchForce(-(gap + (*top).to - (*low).to), -(gap + a.c - b.c), 2.0 * yields);
    if (force > 0.0) {   // pressed apart, and rubbed
      let to = (*top).to + yields * force; let lowTo = (*low).to - yields * force;
      (*top).to = to - $Q.cf * (to - a.c);
      (*low).to = lowTo - $Q.cf * (lowTo - b.c);
    }
  }
  let sums = mat2x3f(vec3f((*top).pull * ((*top).to - (*top).before), ofTop.yz), vec3f((*low).pull * ((*low).to - (*low).before), ofLow.yz));
  (*top).pull *= ofTop.x;
  (*low).pull *= ofLow.x;
  return sums;
}

/** What the microphone hears of a pair: the speed of their mean, half the speed they part at, the air blown out at the rim. */
fn $tellSpeeds(top: $Cell, low: $Cell, blown: f32, rod: f32, row: u32) {
  let at = row + top.k - $PAD * $ROW; let second = at + $E * $E * 5u / 4u; let per = 1.0 / (48000.0 * $Q.dt);
  let x = W[$moved + top.k] - top.before + select(rod, 0.0, top.k == $IDLE); let y = W[$moved + low.k] - low.before;
  rw[at] = 0.5 * (x + y) * per;
  rw[second] = 0.5 * (x - y) * per;
  rw[second + $E * $E] = blown * per;
}

fn $cellOf(n: u32, plate: u32) -> $Cell {
  if (n >= $N) { return $idle($IDLE + plate * $WIN); }
  let place = rou[$ix + n];
  return $load(plate * $N + n, (place / $G - $TOP) * $ROW + place % $G + plate * $WIN);
}

fn $run(id: Thread) {
  let li = id.li;
  for (var first = 0u; first < $WIN; first += $WG) { let k = first + li; if (k < $WIN) { W[$moved + k] = rw[$st + $placeOf(k)]; W[$moved + $WIN + k] = rw[$st + $placeOf(k) + $E]; } }
  for (var first = 0u; first < $AIR; first += $WG) { let i = first + li; if (i < $AIR) { W[$air + i] = 0.0; } }
  $layMasks(li);
  workgroupBarrier();
  $each var top$m = $cellOf(li + $m * $WG, 0u); var low$m = $cellOf(li + $m * $WG, 1u); let edges$m = $edgesOf(top$m.k);
  $each var air$m = $loadAir(li + $m * $WG, top$m.k); W[$airOf(top$m.k)] = air$m.press;
  $each var felt$m = 0.0; if (li + $m * $WG < $N) { felt$m = rw[$cr + 5u * $NI + li + $m * $WG]; }
  if (li == 0u) { $landSticks(); }
  let finger = $fingerTouches(); let stretches = $Q.vk > 0.0; let fresh = $strengthIsNew(li);
  var top = $loadStretch(0u); var low = $loadStretch(1u);
  if (stretches && fresh) {
    var sums = array<f32, 6>();
    $each sums[2] += $stretchAt($near(top$m.k), edges$m).y; sums[5] += $stretchAt($near(low$m.k), edges$m).y;
    $sumAll(id, &sums);
    top.square = sums[2]; low.square = sums[5];
    workgroupBarrier();
  }
  var made = 0u;
  for (var s = 0u; s < $Q.steps; s++) {
    let hits = $strokes(li, s);
    let rod = $rodAt(s);
    if (s % $Q.K == 0u) {   // a sample
      if ($Q.sh > 0.0) {
        $each var turn$m = $turnAt(top$m.k);
        for (var n = 0u; n <= 10u; n++) {
          var sum = $Pair();
          $each sum += $shareOf(&turn$m);
          $shapeSum(id, n, sum);
        }
        let grow = $amounts(id, 0.0);
        for (var n = 10u; n > 0u; n--) {
          $each $addPower(&turn$m, n);
        }
        $each let is$m = turn$m.re + $amount(0u); $follow(&top$m, is$m.x, grow); $follow(&low$m, is$m.y, grow);
        workgroupBarrier();
        $each W[$airOf(top$m.k)] = air$m.press;
        workgroupBarrier();   // (the sums went over it)
      }
      let row = $ringRow(made);
      $each $tellSpeeds(top$m, low$m, air$m.blown, rod.speed, row);
      if (li == 0u) { $hearSticks(made); }
      made++;
    }
    var step = $Step(s, hits, finger, select(0.0, $fingerForce(s), finger), rod, s % $Q.K == $Q.K - 1u, 0.0, 0.0);
    if (stretches) { step.pullTop = $stretchPull(&top, fresh && s == 0u); step.pullLow = $stretchPull(&low, fresh && s == 0u); }
    var all = mat2x3f();
    $each all += $movePair(&top$m, &low$m, &air$m, &felt$m, edges$m, step);
    var backTop = 0.0; var backLow = 0.0;
    if (stretches) {
      var sums = array<f32, 6>(all[0].x, all[0].y, all[0].z, all[1].x, all[1].y, all[1].z);
      $sumAll(id, &sums);
      backTop = $stretchBack(&top, vec3f(sums[0], sums[1], sums[2]));
      backLow = $stretchBack(&low, vec3f(sums[3], sums[4], sums[5]));
    } else {
      workgroupBarrier();
    }
    $each $settle(&top$m, backTop, $IDLE); $settle(&low$m, backLow, $IDLE + $WIN); W[$airOf(top$m.k)] = air$m.press;
    workgroupBarrier();
  }
  for (var first = 0u; first < $WIN; first += $WG) { let k = first + li; if (k < $WIN) { rw[$st + $placeOf(k)] = W[$moved + k]; rw[$st + $placeOf(k) + $E] = W[$moved + $WIN + k]; } }
  $each if (li + $m * $WG < $N) { let n = li + $m * $WG; $save(top$m, n); $save(low$m, $N + n); $saveAir(air$m, n); rw[$cr + 5u * $NI + n] = felt$m; }
  if (li == 0u) {
    $saveStretch(top, 0u);
    $saveStretch(low, 1u);
    for (var i = 0u; i < STICK_WORDS; i++) { rw[$st + 3u * $NN + 8u + i] = W[$stick + i]; }
  }
}
