// What presses on an instrument's cells, a finger or hits, the same for each (runtime/src/grid_step.hpp).

fn $fingerTouches() -> bool {
  return $Q.fdamp > 0.0 || $Q.press0 != 0.0 || $Q.press1 != 0.0 || $Q.rub0 != 0.0 || $Q.rub1 != 0.0;
}
/** How hard it pushes at step s: what it presses, and the noise of its rubbing. */
fn $fingerForce(s: u32) -> f32 {
  let done = f32(s) / f32($Q.steps);
  return $Q.press0 + ($Q.press1 - $Q.press0) * done + ($Q.rub0 + ($Q.rub1 - $Q.rub0) * done) * noise($Q.seed + s);
}

/** On one cell: the push, and what the finger adds to its loss. */
struct $Touch { push: f32, damps: f32 }
fn $touchAt(place: u32, hits: vec4f, finger: bool, fingerForce: f32) -> $Touch {
  var t = $Touch(0.0, 0.0);
  let at = vec2f(f32(place % $G) + 0.5, f32(place / $G) + 0.5);
  if (hits.x != 0.0) { t.push += hits.x * spread(at, $Q.hit[0].at, $Q.hit[0].width); }
  if (hits.y != 0.0) { t.push += hits.y * spread(at, $Q.hit[1].at, $Q.hit[1].width); }
  if (hits.z != 0.0) { t.push += hits.z * spread(at, $Q.hit[2].at, $Q.hit[2].width); }
  if (hits.w != 0.0) { t.push += hits.w * spread(at, $Q.hit[3].at, $Q.hit[3].width); }
  if (finger) {
    let weight = spread(at, vec2f($Q.fx, $Q.fy), $Q.frad);
    t.push += fingerForce * weight;
    t.damps = $Q.fdamp * weight;
  }
  return t;
}
