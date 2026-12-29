// The microphone, for every instrument with a stick: a program of its own after the kit's, in four passes. What it computes is what
// runtime/src/plate_step.hpp's sendOff and hear do; there each sound is sent ahead, here each sample gathers what reaches it, from
// rings of the last 2048 samples' speeds. A pass has a row of workgroups for each voice.

/** A voice: where its regions are; its cells, and one plate's grid; its table's room; 1 if it is two plates; the samples to make; the crossing's filter. */
struct Ear { st: u32, tape: u32, cp: u32, psi: u32, ix: u32, NN: u32, NI: u32, G: u32, room: u32, two: u32, samples: u32, crossing: f32 }
@group(0) @binding(0) var<storage, read> ears: array<Ear>;
@group(0) @binding(1) var<storage, read_write> rw: array<f32>;
@group(0) @binding(2) var<storage, read> ro: array<f32>;
@group(0) @binding(3) var<storage, read> rou: array<u32>;

const LOW = 16384u;       // the lows' ring: 1024 rows of 16 smooth shapes, a row for every four samples
const PATHS = 1664u;      // the paths' share of a batch's samples
fn width(v: Ear) -> u32 { let E = v.G * v.G; return E + E / 4u + v.two * 2u * E; }   // a row of the speeds' ring: cells, their blocks; of two plates, two more
fn word(v: Ear, i: u32) -> u32 { return v.st + 3u * v.NN + 115u + i; }               // the rings' row, how many are filled, the filter's four

/** Each 2 x 2 block's speed: its four cells'. */
@compute @workgroup_size(64)
fn blocks(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) group: vec3u) {
  let v = ears[group.y]; let w = group.x * 64u + li; let E = v.G * v.G; let n = w / (E / 4u);
  if (n >= v.samples) { return; }
  let b = w % (E / 4u); let half = v.G / 2u; let row = v.cp + ((u32(rw[word(v, 0u)]) + n) & 2047u) * width(v);
  let q = row + 2u * (b / half) * v.G + 2u * (b % half);
  rw[row + E + b] = rw[q] + rw[q + 1u] + rw[q + v.G] + rw[q + v.G + 1u];
}

/** How much of each smooth shape is moving, four samples together. */
@compute @workgroup_size(64)
fn shapes(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) group: vec3u) {
  let v = ears[group.y]; let w = group.x * 64u + li; let E = v.G * v.G; let across = width(v);
  let row0 = u32(rw[word(v, 0u)]); let filled = u32(rw[word(v, 1u)]);
  let end = row0 + 3u - (row0 & 3u) + 4u * (w / 16u);   // the four's last sample
  if (end >= row0 + v.samples) { return; }
  let have = filled + end - row0; let shape = v.psi + v.NN + v.room + (w % 16u) * (E / 4u);
  let r0 = v.cp + (end & 2047u) * across + E; let r1 = v.cp + ((end + 2047u) & 2047u) * across + E;
  let r2 = v.cp + ((end + 2046u) & 2047u) * across + E; let r3 = v.cp + ((end + 2045u) & 2047u) * across + E;
  var z = 0.0;
  for (var i = 0u; i < E / 4u; i++) {
    let p = ro[shape + i]; let x0 = rw[r0 + i]; let x1 = rw[r1 + i]; let x2 = rw[r2 + i]; let x3 = rw[r3 + i];
    z += p * (x0 + select(0.0, x1, have >= 1u) + select(0.0, x2, have >= 2u) + select(0.0, x3, have >= 3u));
  }
  rw[v.cp + 2048u * across + ((end / 4u) & 1023u) * 16u + w % 16u] = z;
}

var<workgroup> parts: array<vec2f, 128>;
/**
 * A sample: x, what comes by the paths, to be filtered; y, the rest. A thread asks for eight entries' words together, then for their
 * sounds: asked for one at a time, it would wait for each.
 */
@compute @workgroup_size(128)
fn sums(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) group: vec3u) {
  let v = ears[group.y]; let n = group.x;
  if (n < v.samples) {
    let E = v.G * v.G; let across = width(v); let row0 = u32(rw[word(v, 0u)]); let filled = u32(rw[word(v, 1u)]);
    let many = rou[v.ix + v.NI]; let taps = rou[v.ix + v.NI + 1u + v.room]; let sticky = rou[v.ix + v.NI + 2u + v.room];
    let all = select(many, rou[v.ix + v.NI + 3u + v.room], v.two == 1u);   // the paths' entries, then what the plates' difference sends
    let to = row0 + n + 4096u; let old = min(filled + n, 384u); let low = v.cp + 2048u * across;
    var z = vec2f(0.0);
    for (var e = li; e < all; e += 1024u) {   // an entry: its delay and its cell, and its weight
      $each let e$m = min(e + $m * 128u, all - 1u); let what$m = rou[v.ix + v.NI + 1u + e$m]; let p$m = ro[v.psi + v.NN + e$m];
      $each let x$m = rw[v.cp + ((to - (what$m >> 20u)) & 2047u) * across + (what$m & 0xfffffu)];
      $each let a$m = select(0.0, p$m * x$m, e + $m * 128u < all && (what$m >> 20u) <= old); z += select(vec2f(0.0, a$m), vec2f(a$m, 0.0), e$m < many);
    }
    // the lows
    let late = v.psi + v.NN + v.room + 4u * E; let ago = (to + 1u) & 3u; let reach = min(taps, filled + n + 1u);   // the last four ended this long ago
    for (var e = li * 8u; ago + e / 16u * 4u < reach; e += 1024u) {
      let t = ago + e / 16u * 4u; let q = low + (((to - t) / 4u) & 1023u) * 16u + e % 16u; let r = late + t * 16u + e % 16u;
      $each let p$m = ro[r + $m]; let x$m = rw[q + $m];
      $each z.y += p$m * x$m;
    }
    // the stick's
    let sound = late + 8192u; let ring = low + LOW + PATHS; let end = min(sticky, filled + n + 1u) * 11u;
    for (var e = li; e < end; e += 1024u) {
      $each let e$m = min(e + $m * 128u, end - 1u); let t$m = e$m / 11u; let m$m = e$m % 11u; let p$m = ro[sound + m$m * 256u + t$m]; let x$m = rw[ring + ((to - t$m) & 2047u) * 11u + m$m];
      $each z.y += select(0.0, p$m * x$m, e + $m * 128u < end);
    }
    parts[li] = z;
  }
  workgroupBarrier();
  if (li == 0u && n < v.samples) {
    var z = vec2f(0.0);
    for (var i = 0u; i < 128u; i++) { z += parts[i]; }
    rw[v.cp + 2048u * width(v) + LOW + n] = z.x;
    rw[v.tape + n] = z.y;
  }
}

/** Butterworth's second order above the crossing; `was`, its two integrators. */
fn above(x: f32, was: ptr<function, vec2f>, g: f32) -> f32 {
  const Q = 1.4142135623730951;
  let high = (x - (Q + g) * (*was).x - (*was).y) / (1.0 + g * (g + Q));
  let band = g * high + (*was).x; let low = g * band + (*was).y;
  *was = vec2f(g * high + band, g * band + low);
  return high;
}

var<workgroup> path: array<f32, PATHS>;
/** The paths' share, filtered twice, sample after sample; and the rings' row moves on. */
@compute @workgroup_size(128)
fn filtered(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) group: vec3u) {
  let v = ears[group.y]; let paths = v.cp + 2048u * width(v) + LOW;
  for (var i = li; i < v.samples; i += 128u) { path[i] = rw[paths + i]; }
  workgroupBarrier();
  if (li == 0u && v.samples > 0u) {
    let f = word(v, 2u);
    var first = vec2f(rw[f], rw[f + 1u]); var second = vec2f(rw[f + 2u], rw[f + 3u]);
    for (var i = 0u; i < v.samples; i++) { path[i] = above(above(path[i], &first, v.crossing), &second, v.crossing); }
    let was = vec4f(first, second); let kept = select(was, vec4f(0.0), abs(was) < vec4f(1e-25));
    rw[f] = kept.x; rw[f + 1u] = kept.y; rw[f + 2u] = kept.z; rw[f + 3u] = kept.w;
    let row = word(v, 0u);
    rw[row] = f32((u32(rw[row]) + v.samples) & 4095u);
    rw[row + 1u] = min(rw[row + 1u] + f32(v.samples), 1024.0);   // (more than any sound lasts)
  }
  workgroupBarrier();
  for (var i = li; i < v.samples; i += 128u) { rw[v.tape + i] += path[i]; }
}
