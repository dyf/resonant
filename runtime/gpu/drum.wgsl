// The shaped drum's step: a head, a membrane (runtime/src/membrane_step.cpp).

struct $In {   // MembraneIn
  hit: array<Hit, 4>, time: array<Time, 4>, steps: u32, K: u32, mic: u32, seed: u32, fx: f32, fy: f32, fdamp: f32, frad: f32,
  press0: f32, press1: f32, rub0: f32, rub1: f32, glowKept: f32, rod: f32, rodSpeed: f32, rodTo: f32, rodRate: f32, dt: f32,
  c2: f32, s0: f32, s1: f32, c2_step: f32,
}

/** A cell this thread moves: where it is; the Laplacian a step ago; its recent peak, for the picture. */
struct $Cell { k: u32, lap: f32, glow: f32 }
fn $load(n: u32) -> $Cell {
  if (n >= $NI) { return $Cell($NN, 0.0, 0.0); }   // (there are no more: $NN is none)
  let k = rou[$ix + n];
  return $Cell(k, rw[$cr + n], rw[$st + 2u * $NN + k]);
}
fn $save(cell: $Cell, n: u32) {
  if (n >= $NI) { return; }
  rw[$cr + n] = cell.lap;
  rw[$st + 2u * $NN + cell.k] = cell.glow;
}

/** How hard a hit presses at step s: up and down again as sin^2. */
fn $press(hit: Hit, time: Time, s: u32) -> f32 {
  let through = (f32(s) - time.start) / max(time.last, 1.0);
  if (through < 0.0 || through >= 1.0) { return 0.0; }
  let rise = sine(3.14159265 * through);
  return hit.force * rise * rise;
}

/** A step of one cell, from half `now` of the displacements into the other, where it was a step ago. */
fn $move(cell: ptr<function, $Cell>, now: u32, s: u32, hits: vec4f, finger: bool, fingerForce: f32) {
  let k = (*cell).k;
  if (k >= $NN) { return; }
  let u = $moved + now * $NN + k; let before = $moved + (1u - now) * $NN + k;
  let c = W[u];
  let lap = W[u - 1u] + W[u + 1u] + W[u - $G] + W[u + $G] - 4.0 * c;
  var touch = $Touch(0.0, 0.0);
  if (finger || any(hits != vec4f(0.0))) { touch = $touchAt(k, hits, finger, fingerForce); }
  let loss = $Q.s0 + touch.damps; let c2 = $Q.c2 + $Q.c2_step * f32(s);
  let to = (2.0 * c - (1.0 - loss) * W[before] + c2 * lap + $Q.s1 * (lap - (*cell).lap)) / (1.0 + loss) - touch.push;
  (*cell).lap = lap;
  (*cell).glow = max(abs(to), (*cell).glow * $Q.glowKept);
  W[before] = to;
}

fn $run(li: u32) {
  for (var first = 0u; first < $NN; first += $WG) { let k = first + li; if (k < $NN) { W[$moved + k] = rw[$st + k]; W[$moved + $NN + k] = rw[$st + $NN + k]; } }
  $each var cell$m = $load(li + $m * $WG);
  workgroupBarrier();
  let finger = $fingerTouches();
  var now = 0u; var made = 0u; var heard = 0.0;
  for (var s = 0u; s < $Q.steps; s++) {
    let hits = vec4f($press($Q.hit[0], $Q.time[0], s), $press($Q.hit[1], $Q.time[1], s), $press($Q.hit[2], $Q.time[2], s), $press($Q.hit[3], $Q.time[3], s));
    let fingerForce = select(0.0, $fingerForce(s), finger);
    $each $move(&cell$m, now, s, hits, finger, fingerForce);
    let sampleEnds = s % $Q.K == $Q.K - 1u;
    // the microphone: five cells' mean, over the sample's steps
    var hears = false;
    $each hears = hears || cell$m.k == $Q.mic;
    if (hears) {
      let u = $moved + now * $NN + $Q.mic;
      heard += W[u] + 0.5 * (W[u - 1u] + W[u + 1u] + W[u - $G] + W[u + $G]);
      if (sampleEnds) { rw[$tape + made] = heard / (3.0 * f32($Q.K)); heard = 0.0; }
    }
    if (sampleEnds) { made++; }
    workgroupBarrier();
    now = 1u - now;
  }
  for (var first = 0u; first < $NN; first += $WG) { let k = first + li; if (k < $NN) { rw[$st + k] = W[$moved + now * $NN + k]; rw[$st + $NN + k] = W[$moved + (1u - now) * $NN + k]; } }
  $each $save(cell$m, li + $m * $WG);
}
