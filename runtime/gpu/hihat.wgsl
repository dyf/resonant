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
fn $gapNow(rest: f32, rod: f32, parted: f32) -> f32 {
  // (a gap closed on air is a spring as stiff as the gap is narrow: at a longer step, none is taken so narrow that it would run away)
  return max((rest + rod + parted) * $METRES, $NARROWEST * select(1.0, max(1.0, $Q.dt * 96000.0), $correctFor() > 0.0));
}
/** How many steps the air takes to one of the cymbals' (hihat_step.cpp airSteps). */
fn $airSteps() -> u32 {
  let crossed = $Q.dt * $Q.dt * ($AIR_STIFF / $DENSITY) / ($Q.ax * $Q.ax);
  var n = 1u;
  while (8.0 * crossed > 2.0 * f32(n * n)) { n++; }
  return n;
}
/** A cell's four faces through a step, right, left, up and down: what flows through each (its speed by the gap there), the gap; what
 * share of it the walls and the slit leave in a step of the air's, and what a pascal's rise adds. gap: here; opens: how fast it does. */
struct $Wind { flow: vec4f, wide: vec4f, keep: vec4f, drive: vec4f, gap: f32, opens: f32 }
/** The pressure at the four cells beside, less that here, along each face's way. (Past the kept part's edge an index comes round to the
 * other rim: what is outside counts as 0.) */
fn $rises(at: u32, edges: u32, p: f32) -> vec4f {
  return vec4f($edge(edges, 5u) * W[at + 1u] - p, p - $edge(edges, 6u) * W[at - 1u], $edge(edges, 7u) * W[at + $AIR_ROW] - p, p - $edge(edges, 8u) * W[at - $AIR_ROW]);
}
/** What flows in, and how fast the gap closes, squeeze the cell's air. */
fn $squeeze(air: ptr<function, $Air>, wind: $Wind, dt: f32, idle: bool) {
  let leaves = (wind.flow.x - wind.flow.y + wind.flow.z - wind.flow.w) * (1.0 / $Q.ax);
  (*air).press = select(max((*air).press - dt * $AIR_STIFF / wind.gap * (leaves + wind.opens * ($METRES / $Q.dt)), $VACUUM), 0.0, idle);
}
/** The first of the air's steps, each dt long, at a pair of cells that part by `opens`. */
fn $blow(air: ptr<function, $Air>, at: u32, edges: u32, top: $Near, low: $Near, opens: f32, rod: f32, dt: f32, idle: bool) -> $Wind {
  let gap = $gapNow((*air).gap, rod, top.c - low.c);
  let next = vec4f($gapNow((*air).gapR, rod, top.r - low.r), $gapNow((*air).gapL, rod, top.l - low.l),
                   $gapNow((*air).gapT, rod, top.t - low.t), $gapNow((*air).gapD, rod, top.d - low.d));
  let beyond = vec4f($edge(edges, 5u), $edge(edges, 6u), $edge(edges, 7u), $edge(edges, 8u)); let within = beyond > vec4f(0.0);
  let wide = select(vec4f(gap), 0.5 * (gap + next), within); let speed = vec4f((*air).right, (*air).left, (*air).up, (*air).down);
  let gives = dt / ($DENSITY * select(vec4f(0.5 * $Q.ax + $Q.al), vec4f($Q.ax), within));   // the speed a pascal gives
  let jet = (1.0 - beyond) * (0.5 * dt / (0.5 * $Q.ax + $Q.al)) * abs(speed);
  let keep = 1.0 / (1.0 + dt * (12.0 * $VISCOSITY / $DENSITY) / (wide * wide) + jet);
  let wind = $Wind(keep * (speed - $rises(at, edges, (*air).press) * gives) * wide, wide, keep, keep * gives * wide, gap, opens);
  $squeeze(air, wind, dt, idle);
  return wind;
}
/** The later ones, which take the gaps and the drag as the first found them. */
fn $blowOn(air: ptr<function, $Air>, wind: ptr<function, $Wind>, at: u32, edges: u32, dt: f32, idle: bool) {
  (*wind).flow = (*wind).keep * (*wind).flow - (*wind).drive * $rises(at, edges, (*air).press);
  $squeeze(air, *wind, dt, idle);
}
/** The end of them: the air's speeds, and what leaves at the rim. */
fn $blown(air: ptr<function, $Air>, wind: $Wind, edges: u32, idle: bool, sampleEnds: bool) {
  let speed = wind.flow / wind.wide;
  (*air).right = speed.x; (*air).left = speed.y; (*air).up = speed.z; (*air).down = speed.w;
  let out = 1.0 - vec4f($edge(edges, 5u), $edge(edges, 6u), $edge(edges, 7u), $edge(edges, 8u));
  if (sampleEnds) { (*air).blown = select($Q.ab * (out.x * wind.flow.x - out.y * wind.flow.y + out.z * wind.flow.z - out.w * wind.flow.w), 0.0, idle); }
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
fn $move(cell: ptr<function, $Cell>, felt: ptr<function, f32>, isTop: bool, seen: $Seen, edges: u32, step: $Step, push: f32, pulls: f32) -> vec3f {
  let place = $placeOf((*cell).k); let clamp = ro[$fld + 2u * $NN + place]; let now = (*cell).now; let moved = now - (*cell).before;
  var touch = $Touch(0.0, 0.0);
  if (step.finger || any(step.hits != vec4f(0.0))) { touch = $touchAt(place, step.hits, step.finger, step.fingerForce); }
  // pressed together, the pair stops sooner: not until the rod is down to where the rims meet, fully from half a millimetre below
  let pressed = $Q.sc * saturate(-step.rod.place / (0.5 * $MM));
  let loss = $Q.s0 + touch.damps + pressed; let yields = 1.0 / (1.0 + loss);
  var moves = (1.0 - loss) * moved + $metalForce(cell, seen, edges, step.s);
  if (isTop) {   // its middle is on the clutch's felts, which spring back at once and, some of it, a little late
    *felt = $Q.fr * (*felt + $Q.fk * clamp * moved);
    moves -= $Q.rk * clamp * now + *felt;
  }
  let cup = !isTop && clamp > 0.5;   // the bottom one's is held fast
  let pull = pulls * seen.stretch.x; let give = select(yields, 0.0, cup);   // (how far a push moves it)
  // (one push after the other: added up first, the rounding, alike in all the cells of a plate that moves as one, carried the top one
  // five times as far from where the CPU has it)
  (*cell).to = select(now + moves * yields - touch.push - select(0.0, step.rod.acceleration, isTop) + push, 0.0, cup);
  (*cell).pull = pull;
  return vec3f(give, give * pull * pull, seen.stretch.y);
}

/** What a pair sees of its neighbours in a step, and the air there. */
struct $Pairs { top: $Seen, low: $Seen, wind: $Wind }
fn $seePair(top: ptr<function, $Cell>, low: ptr<function, $Cell>, air: ptr<function, $Air>, edges: u32, rod: $Rod, airDt: f32, corrected: bool) -> $Pairs {
  let a = $near($moved + (*top).k); let b = $near($moved + (*low).k);
  let opens = (a.c - (*top).before) - (b.c - (*low).before) + rod.speed;
  let wind = $blow(air, $airOf((*top).k), edges, a, b, opens, rod.place, airDt, (*top).k == $IDLE);
  return $Pairs($see(top, a, edges, corrected), $see(low, b, edges, corrected), wind);
}

/** Sends a pair of cells on its way; what each adds to its plate's sums for the stretching. */
fn $movePair(top: ptr<function, $Cell>, low: ptr<function, $Cell>, sees: $Pairs, air: ptr<function, $Air>, felt: ptr<function, f32>, edges: u32, step: $Step) -> mat2x3f {
  let a = (*top).now; let b = (*low).now; let idle = (*top).k == $IDLE;
  $blown(air, sees.wind, edges, idle, step.sampleEnds);
  let push = $Q.af * (*air).press;
  var none = 0.0;
  let ofTop = $move(top, felt, true, sees.top, edges, step, push, step.pullTop);
  let ofLow = $move(low, &none, false, sees.low, edges, step, -push, step.pullLow);
  if (idle) { (*top).to = 0.0; (*low).to = 0.0; }
  if ((*air).gap < $MEET) {
    let gap = (*air).gap + step.rod.place; let yields = 1.0 / (1.0 + $Q.s0);   // how far a push moves a cell (its finger's damping left out)
    let force = $touchForce(-(gap + (*top).to - (*low).to), -(gap + a - b), 2.0 * yields);
    if (force > 0.0) {   // pressed apart, and rubbed
      let to = (*top).to + yields * force; let lowTo = (*low).to - yields * force;
      (*top).to = to - $Q.cf * (to - a);
      (*low).to = lowTo - $Q.cf * (lowTo - b);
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

/** Where cell n of the list (the top one's, then the bottom one's) is in the window. */
fn $inWindow(n: u32) -> u32 {
  let place = rou[$ix + n % $N];
  return (place / $G - $TOP) * $ROW + place % $G + n / $N * $WIN;
}
fn $cellOf(n: u32, plate: u32, correctFor: f32) -> $Cell {
  if (n >= $N) { return $idle($IDLE + plate * $WIN); }
  return $load(plate * $N + n, correctFor);
}

fn $run(id: Thread) {
  let li = id.li;
  let correctFor = $correctFor(); let corrected = $CORRECTS == 1u && correctFor > 0.0; let was = $wasCorrectedFor(li);
  if ($CORRECTS == 1u) {
    for (var k = li; k < 2u * $WIN; k += $WG) { W[$through + k] = 0.0; }
    workgroupBarrier();
    if (was >= 0.0 && was != correctFor) { $correct(li, was, correctFor); }
  }
  for (var first = 0u; first < $WIN; first += $WG) { let k = first + li; if (k < $WIN) { W[$moved + k] = rw[$st + $placeOf(k)]; W[$moved + $WIN + k] = rw[$st + $placeOf(k) + $E]; } }
  for (var first = 0u; first < $AIR; first += $WG) { let i = first + li; if (i < $AIR) { W[$air + i] = 0.0; } }
  $layMasks(li);
  workgroupBarrier();
  $each var top$m = $cellOf(li + $m * $WG, 0u, correctFor); var low$m = $cellOf(li + $m * $WG, 1u, correctFor); let edges$m = $edgesOf(top$m.k);
  $each var air$m = $loadAir(li + $m * $WG, top$m.k); W[$airOf(top$m.k)] = air$m.press;
  $each var felt$m = 0.0; if (li + $m * $WG < $N) { felt$m = rw[$cr + 5u * $NI + li + $m * $WG]; }
  if (li == 0u) { $landSticks(); }
  let finger = $fingerTouches(); let stretches = $Q.vk > 0.0; let fresh = $strengthIsNew(li);
  var top = $loadStretch(0u); var low = $loadStretch(1u);
  if (stretches && fresh) {
    var sums = array<f32, 6>();
    $each sums[2] += $stretchAt($near($moved + top$m.k), edges$m).y; sums[5] += $stretchAt($near($moved + low$m.k), edges$m).y;
    $sumAll(id, &sums);
    top.square = sums[2]; low.square = sums[5];
    workgroupBarrier();
  }
  let start = $firstSample(); let curved = $curveEvery(correctFor); let since = f32($Q.K * curved);
  let airSteps = $airSteps(); let airDt = $Q.dt / f32(airSteps);
  var made = 0u;
  for (var s = 0u; s < $Q.steps; s++) {
    let hits = $strokes(li, s);
    let rod = $rodAt(s);
    if (s % $Q.K == 0u) {   // a sample
      if ($Q.sh > 0.0 && (start + made) % curved == 0u) {
        $each var turn$m = $turnAt(top$m.k);
        for (var n = 0u; n <= 10u; n++) {
          var sum = $Pair();
          $each sum += $shareOf(&turn$m);
          $shapeSum(id, n, sum);
        }
        let grow = $amounts(id, 0.0, since);
        for (var n = 10u; n > 0u; n--) {
          $each $addPower(&turn$m, n);
        }
        $each let is$m = turn$m.re + $amount(0u); $follow(&top$m, is$m.x, grow, since); $follow(&low$m, is$m.y, grow, since);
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
    $each var sees$m = $seePair(&top$m, &low$m, &air$m, edges$m, rod, airDt, corrected);
    // the air's other steps and the corrected bending's turns, side by side: they wait for the same barriers
    for (var turn = 1u; turn < max(airSteps, select(1u, 2u, corrected)); turn++) {
      workgroupBarrier();
      $each W[$airOf(top$m.k)] = air$m.press;
      if (corrected && turn == 1u) {
        $each sees$m.top.bend = $bentAt($near($through + top$m.k), $placeOf(top$m.k)); sees$m.low.bend = $bentAt($near($through + low$m.k), $placeOf(low$m.k));
      }
      workgroupBarrier();
      if (turn < airSteps) {
        $each $blowOn(&air$m, &sees$m.wind, $airOf(top$m.k), edges$m, airDt, top$m.k == $IDLE);
      }
      if (corrected && turn == 1u) {
        $each $sendForce(top$m, sees$m.top.bend); $sendForce(low$m, sees$m.low.bend);
      }
    }
    if (corrected) {
      workgroupBarrier();
      $each sees$m.top.bend = $takeForces(top$m, sees$m.top.bend); sees$m.low.bend = $takeForces(low$m, sees$m.low.bend);
    }
    var all = mat2x3f();
    $each all += $movePair(&top$m, &low$m, sees$m, &air$m, &felt$m, edges$m, step);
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
    $saveCorrectedFor(correctFor);
    for (var i = 0u; i < STICK_WORDS; i++) { rw[$st + 3u * $NN + 8u + i] = W[$stick + i]; }
  }
}
