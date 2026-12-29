// Between batches, when a step's length changes to `ratio` times as many a second: a velocity is kept as what a step moves, so what
// was a step ago is put where a step of the new length would have had it. A program of its own for each voice.

struct Change { ratio: f32, pad0: f32, pad1: f32, pad2: f32 }
@group(0) @binding(0) var<uniform> change: Change;
@group(0) @binding(1) var<storage, read_write> rw: array<f32>;
@group(0) @binding(2) var<storage, read> rou: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let n = id.x; let ratio = change.ratio;
  if (n >= $NI) { return; }
  let k = $st + rou[$ix + n]; let c = rw[k];
  rw[k + $NN] = c - (c - rw[k + $NN]) / ratio;   // (its neighbours read only where it is now)
  let lap = rw[k - 1u] + rw[k + 1u] + rw[k - $G] + rw[k + $G] - 4.0 * c;
  rw[$cr + n] = (1.0 - 1.0 / ratio) * lap + rw[$cr + n] / ratio;
  if ($PLATES == 0u) { return; }
  rw[$cr + 4u * $NI + n] /= ratio;   // what the curve's smooth part grows by a step (plate.wgsl)
  if (n == 0u) {                     // and the sticks: their tips' speed, their shapes'
    for (var h = 0u; h < 4u; h++) {
      let stick = $st + 3u * $NN + 8u + h * 24u;
      rw[stick + 1u] /= ratio;
      for (var m = 0u; m < 11u; m++) { rw[stick + 13u + m] /= ratio; }
    }
  }
}
