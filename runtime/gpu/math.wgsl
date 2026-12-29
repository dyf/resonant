// What every program starts with. The device's own sin and exp may be as far off as they like, and what is recorded with one would not
// match on another; these are the CPU's (runtime/src/grid_step.hpp).
//
// In all of the kit's programs, a loop over the workgroup's memory goes round as often for every thread (`first += $WG`, and a test
// inside), not from `li` for as long as there is something left. With one of those in any voice's program, NVIDIA's driver 621 loses
// barriers in the others': the hi-hat beside a drum took twice as long and came out as NaN.

/** sin x, within 1e-6. */
fn sine(angle: f32) -> f32 {
  var x = angle - round(angle * 0.159154943) * 6.28318531;
  if (x > 1.57079633) { x = 3.14159265 - x; } else if (x < -1.57079633) { x = -3.14159265 - x; }
  let x2 = x * x;
  return x * (1.0 - x2 * (0.16666667 - x2 * (0.0083333310 - x2 * (0.00019840874 - x2 * 2.7525562e-6))));
}
/** e^x, to 2e-7 of it: 2 to a whole power by the bits, a polynomial for the rest. */
fn expo(x: f32) -> f32 {
  if (x < -80.0) { return 0.0; }
  let t = min(x, 80.0) * 1.44269504; let whole = floor(t); let f = t - whole;
  let p = 1.0 + f * (0.6931472 + f * (0.2402265 + f * (0.0555041 + f * (0.0096181 + f * 0.0013334))));
  return p * bitcast<f32>(u32(i32(whole) + 127) << 23u);
}
/** Noise, -1 to 1: a number of its own for each n. */
fn noise(n: u32) -> f32 {
  var h = n * 747796405u + 2891336453u;
  h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
  h = (h >> 22u) ^ h;
  return f32(h) / 4294967295.0 * 2.0 - 1.0;
}

/** A hit: where, how wide, how hard; the step it starts at, from the batch's first, and how many it lasts. */
struct Hit { at: vec2f, width: f32, force: f32 }
struct Time { start: f32, last: f32, pad: vec2f }
/** How much of a push at `centre`, `width` wide, is on the cell at `at`. */
fn spread(at: vec2f, centre: vec2f, width: f32) -> f32 {
  let d = at - centre;
  return expo(-dot(d, d) / (2.0 * width * width));
}
