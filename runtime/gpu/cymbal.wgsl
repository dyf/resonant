// A cymbal's step: one plate (plate.wgsl), its middle resting on felts (runtime/src/cymbal_step.cpp).

struct $In {   // CymbalIn
  hit: array<Hit, 4>, time: array<Time, 4>, steps: u32, K: u32, mic: u32, seed: u32, fx: f32, fy: f32, fdamp: f32, frad: f32,
  press0: f32, press1: f32, rub0: f32, rub1: f32, glowKept: f32, rod: f32, rodSpeed: f32, rodTo: f32, rodRate: f32, dt: f32,
  mu2: f32, s0: f32, s1: f32, s2: f32, vk: f32, rk: f32, hd: f32, hr: f32, stm: f32, stk: f32, stv: f32, eh: f32, er: f32, es: f32, sh: f32,
  sf: f32, kr: f32, mu2_step: f32,
}
const $HAND = 0.2345;   // s: how soon the hand stops the stick's ring

// what plate.wgsl keeps for each plate: here one number
alias $Each = f32;
alias $Pair = vec2f;
fn $movedAt(k: u32) -> $Each { return W[$moved + k]; }
fn $pairOf(p: vec2f, moved: $Each) -> $Pair { return p * moved; }
fn $amount(shape: u32) -> $Each { return W[$shape + shape]; }

/** Where the window's cell k is in the buffers: the window is the grid. */
fn $placeOf(k: u32) -> u32 { return k; }
/** Where cell n of the list is in the window. */
fn $inWindow(n: u32) -> u32 { return rou[$ix + n]; }
fn $cellOf(n: u32, correctFor: f32) -> $Cell {
  if (n >= $NI) { return $idle($IDLE); }
  return $load(n, correctFor);
}

/** Sends a cell on its way in step s; what it adds to the stretching's sums. */
fn $move(cell: ptr<function, $Cell>, seen: $Seen, edges: u32, s: u32, hits: vec4f, finger: bool, fingerForce: f32, pulls: f32) -> vec3f {
  let place = $placeOf((*cell).k); let now = (*cell).now; let clamp = ro[$fld + $NN + place]; let felt = ro[$fld + 2u * $NN + place];
  var touch = $Touch(0.0, 0.0);
  if (finger || any(hits != vec4f(0.0))) { touch = $touchAt(place, hits, finger, fingerForce); }
  let loss = $Q.s0 + touch.damps + $Q.sf * felt; let give = 1.0 / (1.0 + loss);
  let moves = (1.0 - loss) * (now - (*cell).before) + $metalForce(cell, seen, edges, s) - $Q.rk * clamp * now;
  let to = select(now + moves * give - touch.push, 0.0, place == $IDLE); let pull = pulls * seen.stretch.x;
  (*cell).to = to;
  (*cell).pull = give * pull;
  return vec3f(pull * (to - (*cell).before), give * pull * pull, seen.stretch.y);
}

fn $run(id: Thread) {
  let li = id.li;
  let correctFor = $correctFor(); let corrected = $CORRECTS == 1u && correctFor > 0.0; let was = $wasCorrectedFor(li);
  if ($CORRECTS == 1u) {
    for (var k = li; k < $WIN; k += $WG) { W[$through + k] = 0.0; }
    workgroupBarrier();
    if (was >= 0.0 && was != correctFor) { $correct(li, was, correctFor); }
  }
  for (var k = li; k < $WIN; k += $WG) { W[$moved + k] = rw[$st + k]; }
  $layMasks(li);
  workgroupBarrier();
  $each var cell$m = $cellOf(li + $m * $WG, correctFor); let edges$m = $edgesOf(cell$m.k);
  if (li == 0u) { $landSticks(); }
  let finger = $fingerTouches(); let stretches = $Q.vk > 0.0; let fresh = $strengthIsNew(li);
  var plate = $loadStretch(0u);
  if (stretches && fresh) {
    var sums = array<f32, 3>();
    $each sums[2] += $stretchAt($near($moved + cell$m.k), edges$m).y;
    $sumAll(id, &sums);
    plate.square = sums[2];
    workgroupBarrier();
  }
  let first = $firstSample(); let curved = $curveEvery(correctFor); let since = f32($Q.K * curved);
  var made = 0u;
  for (var s = 0u; s < $Q.steps; s++) {
    let hits = $strokes(li, s);
    let fingerForce = select(0.0, $fingerForce(s), finger);
    if (s % $Q.K == 0u) {   // a sample
      if ($Q.sh > 0.0 && (first + made) % curved == 0u) {
        $each var turn$m = $turnAt(cell$m.k);
        for (var n = 0u; n <= 10u; n++) {
          var sum = $Pair();
          $each sum += $shareOf(&turn$m);
          $shapeSum(id, n, sum);
        }
        let grow = $amounts(id, $Q.kr, since);
        for (var n = 10u; n > 0u; n--) {
          $each $addPower(&turn$m, n);
        }
        $each $follow(&cell$m, turn$m.re + $amount(0u), grow, since);
        workgroupBarrier();
      }
      let row = $ringRow(made);
      $each rw[row + cell$m.k] = (W[$moved + cell$m.k] - cell$m.before) / (48000.0 * $Q.dt);
      if (li < STICK_SHAPES) { $hearSticks(li, made); }
      made++;
    }
    var pulls = 0.0;
    if (stretches) { pulls = $stretchPull(&plate, fresh && s == 0u); }
    $each var seen$m = $see(&cell$m, $near($moved + cell$m.k), edges$m, corrected);
    if (corrected) {
      workgroupBarrier();
      $each seen$m.bend = $bentAt($near($through + cell$m.k), $placeOf(cell$m.k));
      workgroupBarrier();
      $each $sendForce(cell$m, seen$m.bend);
      workgroupBarrier();
      $each seen$m.bend = $takeForces(cell$m, seen$m.bend);
    }
    var all = vec3f(0.0);
    $each all += $move(&cell$m, seen$m, edges$m, s, hits, finger, fingerForce, pulls);
    var back = 0.0;
    if (stretches) {
      var sums = array<f32, 3>(all.x, all.y, all.z);
      $sumAll(id, &sums);
      back = $stretchBack(&plate, vec3f(sums[0], sums[1], sums[2]));
    } else {
      workgroupBarrier();
    }
    $each $settle(&cell$m, back, $IDLE);
    if (s % 8u == 7u) {
      $each $glowOn(cell$m);
    }
    if (s + 1u == $Q.steps) {
      $each if (li + $m * $WG < $NI) { $saveBend(seen$m, li + $m * $WG); }
    }
    workgroupBarrier();
  }
  for (var k = li; k < $WIN; k += $WG) { rw[$st + k] = W[$moved + k]; }
  $each if (li + $m * $WG < $NI) { $save(cell$m, li + $m * $WG); }
  if (li == 0u) {
    $saveStretch(plate, 0u);
    $saveCorrectedFor(correctFor);
    for (var i = 0u; i < STICK_WORDS; i++) { rw[$st + 3u * $NN + 8u + i] = W[$stick + i]; }
  }
}
