/** What session.test.js and wire.test.js render, each in a worker thread (elsewhere.js). */
import { rt } from '../engine.js';

/** The C++ render of a score: { left, right, stems }; wire: its messages cross the wire to the mix and back. */
export function native(score, rate, seed, wire = false) {
  const sp = rt.stringToNewUTF8(JSON.stringify(score));
  const o = rt._rs_offline_render(sp, rate, seed, 1, wire ? 1 : 0);
  rt._free(sp);
  try {
    const err = rt.UTF8ToString(rt._rs_rendered_error(o));
    if (err) throw new Error(err);
    const n = rt._rs_rendered_length(o), f32 = (p) => new Float32Array(rt.HEAPU8.buffer, p, n).slice();
    const stems = {};
    for (let i = 0; i < rt._rs_rendered_stems(o); i++) stems[rt.UTF8ToString(rt._rs_rendered_stem_name(o, i))] = f32(rt._rs_rendered_stem(o, i));
    return { left: f32(rt._rs_rendered_left(o)), right: f32(rt._rs_rendered_right(o)), stems };
  } finally { rt._rs_rendered_free(o); }
}

/** Each piece's view after the score; wire: over the wire. */
export function views(score, { wire = false } = {}) {
  const sp = rt.stringToNewUTF8(JSON.stringify(score));
  const r = rt._rs_views(sp, 48000, score.seed ?? 1, wire ? 1 : 0, -1);
  rt._free(sp);
  try {
    const v = JSON.parse(rt.UTF8ToString(r));
    if (v.error) throw new Error(v.error);
    return v;
  } finally { rt._free(r); }
}
