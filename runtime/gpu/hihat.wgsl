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
const $LAYER = 0.35;               // m/s: what the thin layers at the walls take, and what of it follows the air's speed late (hihat_step.cpp)
const $LAYER_FAST = 1.9;
const $LATE = 25133.0;             // 1/s

/** The air at a pair of cells: the gap at rest; those beside it, right, left, up and down, two numbers of 16 bits in each; the pressure;
 * its speed through the four faces; what leaves at the rim; that speed as the walls' layers follow it, late. */
struct $Air { gap: f32, beside: vec2u, press: f32, speed: vec4f, blown: f32, late: vec4f }
/** Where the pressure at cell k is in the workgroup's memory. It is kept for the middle of the window alone: $CROP cells less all
 * round, $AIR_ROW a row. */
fn $airOf(k: u32) -> u32 { return $air + (k / $ROW - $CROP) * $AIR_ROW + (k % $ROW - $CROP); }
fn $loadAir(n: u32, k: u32) -> $Air {
  if (n >= $N) { return $Air(1e4, vec2u(pack2x16float(vec2f(1e4))), 0.0, vec4f(0.0), 0.0, vec4f(0.0)); }
  let gap = $fld + 3u * $NN + $placeOf(k); let c = $cr + n;
  let beside = min(vec4f(ro[gap + 1u], ro[gap - 1u], ro[gap + $G], ro[gap - $G]), vec4f(1e4));   // (outside it is 1e9: more than 16 bits hold)
  return $Air(ro[gap], vec2u(pack2x16float(beside.xy), pack2x16float(beside.zw)), rw[c + 6u * $NI],
              vec4f(rw[c + 8u * $NI], rw[c + 7u * $NI], rw[c + 10u * $NI], rw[c + 9u * $NI]), rw[c + 11u * $NI],
              vec4f(rw[c + 12u * $NI], rw[c + 13u * $NI], rw[c + 14u * $NI], rw[c + 15u * $NI]));
}
fn $saveAir(air: $Air, n: u32) {
  let c = $cr + n;
  rw[c + 6u * $NI] = air.press; rw[c + 7u * $NI] = air.speed.y; rw[c + 8u * $NI] = air.speed.x; rw[c + 9u * $NI] = air.speed.w;
  rw[c + 10u * $NI] = air.speed.z; rw[c + 11u * $NI] = air.blown;
  rw[c + 12u * $NI] = air.late.x; rw[c + 13u * $NI] = air.late.y; rw[c + 14u * $NI] = air.late.z; rw[c + 15u * $NI] = air.late.w;
}

/** The narrowest a gap is taken: one closed on air is a spring as stiff as the gap is narrow, and at a longer step it would run away. */
fn $narrowest() -> f32 { return $NARROWEST * select(1.0, max(1.0, $Q.dt * 96000.0), $correctFor() > 0.0); }
/** How many steps the air takes to one of the cymbals' (hihat_step.cpp airSteps). */
fn $airSteps() -> u32 {
  let crossed = $Q.dt * $Q.dt * ($AIR_STIFF / $DENSITY) / ($Q.ax * $Q.ax);
  var n = 1u;
  while (8.0 * crossed > 2.0 * f32(n * n)) { n++; }
  return n;
}
/** A cell's four faces through a step, right, left, up and down: the gap at each, and what share of the air's speed the walls and the
 * slit leave there in a step of the air's; how much a step's flow in raises the pressure. */
struct $Wind { wide: vec4f, keep: vec4f, stiff: f32 }
/** What the air's laws are the same in for every cell: a step of its own, the narrowest gap, how much wider
 * than a cell's gap a face of it may be, how much the walls' layers follow the air in a step. */
struct $AirLaw { dt: f32, narrowest: f32, widest: f32, follows: f32 }
/** Which of the four cells beside are in the cymbal. */
fn $beyond(edges: u32) -> vec4f { return vec4f($edge(edges, 5u), $edge(edges, 6u), $edge(edges, 7u), $edge(edges, 8u)); }
/** One of the air's steps: the pressure's slope drives it through the faces, against their drag; what flows in, and how fast the gap
 * closes (opens: how fast the pair parts), squeeze the cell's air. */
fn $squeeze(air: ptr<function, $Air>, wind: $Wind, at: u32, beyond: vec4f, opens: f32, dt: f32, idle: bool) {
  let p = (*air).press;
  // (past the kept part's edge an index comes round to the other rim: what is outside counts as 0)
  let beside = beyond * vec4f(W[at + 1u], W[at - 1u], W[at + $AIR_ROW], W[at - $AIR_ROW]);
  let gives = select(vec4f(dt / ($DENSITY * (0.5 * $Q.ax + $Q.al))), vec4f(dt / ($DENSITY * $Q.ax)), beyond > vec4f(0.0));   // the speed a pascal gives
  let speed = wind.keep * ((*air).speed + dt * $LAYER_FAST / wind.wide * (*air).late - vec4f(beside.x - p, p - beside.y, beside.z - p, p - beside.w) * gives);
  let flow = speed * wind.wide; let leaves = (flow.x - flow.y + flow.z - flow.w) * (1.0 / $Q.ax);
  (*air).speed = speed;
  (*air).press = select(max(p - wind.stiff * (leaves + opens * ($METRES / $Q.dt)), $VACUUM), 0.0, idle);
}
/** The first of them, at a pair of cells. The later ones take the gaps and the drag as it found them. */
fn $blow(air: ptr<function, $Air>, at: u32, edges: u32, top: $Near, low: $Near, opens: f32, rod: f32, law: $AirLaw, idle: bool) -> $Wind {
  // (the gap here as the cells beside have it: a face is as wide from either side)
  let gap = max((unpack2x16float(pack2x16float(vec2f(min((*air).gap, 1e4), 0.0))).x + rod + (top.c - low.c)) * $METRES, law.narrowest);
  let rest = vec4f(unpack2x16float((*air).beside.x), unpack2x16float((*air).beside.y));
  let next = max((rest + rod + vec4f(top.r - low.r, top.l - low.l, top.t - low.t, top.d - low.d)) * $METRES, vec4f(law.narrowest));
  let beyond = $beyond(edges); let wide = select(vec4f(gap), min(0.5 * (gap + next), law.widest * min(vec4f(gap), next)), beyond > vec4f(0.0)); let square = wide * wide;
  let jet = (1.0 - beyond) * (0.5 * law.dt / (0.5 * $Q.ax + $Q.al)) * abs((*air).speed);
  let wind = $Wind(wide, square / (square * (1.0 + jet) + law.dt * (12.0 * $VISCOSITY / $DENSITY) + law.dt * ($LAYER + $LAYER_FAST) * wide), law.dt * $AIR_STIFF / gap);
  $squeeze(air, wind, at, beyond, opens, law.dt, idle);
  return wind;
}
/** What leaves at the rim in a sample's last step. */
fn $leaves(air: $Air, wind: $Wind, edges: u32, idle: bool) -> f32 {
  let out = (1.0 - $beyond(edges)) * air.speed * wind.wide;
  return select($Q.ab * (out.x - out.y + out.z - out.w), 0.0, idle);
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
/** How much faster the pair parts than a step ago, before the cells move. */
fn $opens(top: $Cell, low: $Cell, rod: f32) -> f32 { return (top.now - top.before) - (low.now - low.before) + rod; }
fn $seePair(top: ptr<function, $Cell>, low: ptr<function, $Cell>, air: ptr<function, $Air>, edges: u32, rod: $Rod, law: $AirLaw, corrected: bool) -> $Pairs {
  let a = $near($moved + (*top).k); let b = $near($moved + (*low).k);
  let ofTop = $see(top, a, edges, corrected); let ofLow = $see(low, b, edges, corrected);
  return $Pairs(ofTop, ofLow, $blow(air, $airOf((*top).k), edges, a, b, $opens(*top, *low, rod.speed), rod.place, law, (*top).k == $IDLE));
}

/** Sends a pair of cells on its way; what each adds to its plate's sums for the stretching. */
fn $movePair(top: ptr<function, $Cell>, low: ptr<function, $Cell>, sees: $Pairs, air: ptr<function, $Air>, felt: ptr<function, f32>, edges: u32, step: $Step) -> mat2x3f {
  let a = (*top).now; let b = (*low).now; let idle = (*top).k == $IDLE;
  if (step.sampleEnds) { (*air).blown = $leaves(*air, sees.wind, edges, idle); }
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
  let airSteps = $airSteps(); let airStep = $Q.dt / f32(airSteps);
  let law = $AirLaw(airStep, $narrowest(), 0.45 * $Q.ax * $Q.ax * $DENSITY / ($AIR_STIFF * airStep * airStep), 1.0 - expo(-$LATE * $Q.dt));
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
      if (li < STICK_SHAPES) { $hearSticks(li, made); }
      made++;
    }
    var step = $Step(s, hits, finger, select(0.0, $fingerForce(s), finger), rod, s % $Q.K == $Q.K - 1u, 0.0, 0.0);
    if (stretches) { step.pullTop = $stretchPull(&top, fresh && s == 0u); step.pullLow = $stretchPull(&low, fresh && s == 0u); }
    $each var sees$m = $seePair(&top$m, &low$m, &air$m, edges$m, rod, law, corrected);
    // the air's other steps and the corrected bending's turns, side by side: they wait for the same barriers
    for (var turn = 1u; turn < max(airSteps, select(1u, 2u, corrected)); turn++) {
      workgroupBarrier();
      $each W[$airOf(top$m.k)] = air$m.press;
      if (corrected && turn == 1u) {
        $each sees$m.top.bend = $bentAt($near($through + top$m.k), $placeOf(top$m.k)); sees$m.low.bend = $bentAt($near($through + low$m.k), $placeOf(low$m.k));
      }
      workgroupBarrier();
      if (turn < airSteps) {
        $each $squeeze(&air$m, sees$m.wind, $airOf(top$m.k), $beyond(edges$m), $opens(top$m, low$m, rod.speed), law.dt, top$m.k == $IDLE);
      }
      if (corrected && turn == 1u) {
        $each $sendForce(top$m, sees$m.top.bend); $sendForce(low$m, sees$m.low.bend);
      }
    }
    if (corrected) {
      workgroupBarrier();
      $each sees$m.top.bend = $takeForces(top$m, sees$m.top.bend); sees$m.low.bend = $takeForces(low$m, sees$m.low.bend);
    }
    $each air$m.late += law.follows * (air$m.speed - air$m.late);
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
    if (s % 8u == 7u) {
      $each $glowOn(top$m); $glowOn(low$m);
    }
    if (s + 1u == $Q.steps) {
      $each if (li + $m * $WG < $N) { $saveBend(sees$m.top, li + $m * $WG); $saveBend(sees$m.low, $N + li + $m * $WG); }
    }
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
