/**
 * Declarative controls: each instrument lists the controls it has (spec.controls), and the page draws them,
 * keeps each instrument's values, and applies a change as the control says. An instrument's settings start
 * from its controls' defaults (defaultsFor). Adding an instrument adds its controls with no page code.
 *
 *   slider(id, label, [lo, hi], def, opts)   a range (min 0, max 1, step 0.01 unless opts say otherwise);
 *                                            lo and hi: what the two ends sound like
 *   choice(id, label, options, def, opts)    buttons: options [[value, label], ...]
 *   hold(id, label, text, action, opts)      a button held down (the hi-hat's foot): the page's action named
 *
 * opts.about: what the control does, in a sentence or two, with real units where there are any (how the physics
 * reads it). The page shows it on hover; `resonant pieces --controls` and resonant.instruments() give it to scripts.
 * A shared control's sound depends on the instrument: about(c, text) gives a copy its own.
 *
 * on: what a change does —
 *   'params'   new parameters for the running simulation (the default)
 *   'rebuild'  rebuild the instrument (shape, size)
 *   'next'     nothing now: read at the next hit (the mallet)
 *   'rod'      move the hi-hat's rod (the pedal)
 *   any other  the voice's method of that name, called with the settings (e.g. the kick's setBeater)
 * Values are numbers unless a choice's are words. id is the settings key the instrument's physics reads.
 */
export const slider = (id, label, [lo, hi], def, opts = {}) => ({ kind: 'slider', id, label, lo, hi, def, min: 0, max: 1, step: 0.01, on: 'params', ...opts });
export const choice = (id, label, options, def, opts = {}) => ({ kind: 'choice', id, label, options, def, on: 'params', ...opts });
export const hold = (id, label, text, action, opts = {}) => ({ kind: 'hold', id, label, text, action, ...opts });
export const about = (c, text) => ({ ...c, about: text });

/** An instrument's settings before anyone touches its controls. */
export function defaultsFor(spec) {
  const d = { shape: 'round' };
  for (const c of spec.controls ?? []) if ('def' in c) d[c.id] = c.def;
  return d;
}

// shared by several instruments
export const SHAPE = choice('shape', 'Shape', [['round', 'Round'], ['square', 'Square'], ['star', 'Star'], ['heart', 'Heart']], 'round',
  { on: 'rebuild', about: 'The outline of the head: it sets which overtones ring and how they are spaced, so each shape has its own colour and a slightly different note.' });
export const THICKNESS = slider('tension', 'Thickness', ['thin, dark', 'thick, bright'], 0.4,
  { about: 'How stiff the metal is: thicker is higher and brighter, and loses its very highest tones to the air sooner, as a ride does.' });
export const WASH = slider('wash', 'Wash', ['clean ride ping', 'crashy shimmer'], 0.6,
  { about: 'How much the metal stretches as it bends, which spreads a hit\'s energy into a shimmer that builds after the stroke. 0 rings clean; hit harder for more.' });
export const DAMPING = slider('damp', 'Damping', ['ringing', 'muffled'], 0.3);
export const MALLET = slider('hard', 'Mallet', ['felt', 'wood stick'], 0.55, { on: 'next' });
