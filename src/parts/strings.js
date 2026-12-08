/**
 * Components for strings (src/parts/assembly.js), and the string instruments as assemblies (the bass, the
 * guitar): a part per string (both polarizations in it), their tension modulation, the hands (plucks; damping by the fretting hand,
 * the palm, a finger on the string), retuning at the frets, and the pickups.
 *
 * The host computes each string's tables (src/strings/model.js) and writes them into the next arrays; a `tune`
 * event switches one string to them at its sample, keeping the modes' motion (a hammer-on, a slide's step, a new
 * note on a ringing string). A `pluck` switches the string's plucking weights the same way.
 */
import { assemble } from './assembly.js';
import { tensionModulation } from './components.js';

const sel = (i) => `str == ${i}.0`;

/** Per-mode arrays that a `tune` event switches, for one part (str: its index), to the host's next values. */
export const tunable = (names) => (a) => ({
  perMode: Object.fromEntries(names.map((n) => [n, 'state'])),
  arrays: names.map((n) => ({ name: `${n}n`, kind: 'state', size: (c) => c.M, next: true })),
  events: { tune: { args: ['str'], mode: Object.fromEntries(a.parts.map((p, i) => [p, `if (${sel(i)}) { ${names.map((n) => `@${n} = ${n}n[i];`).join(' ')} }`])) } },
});

/**
 * The hands on the strings. A pluck: the finger (or pick) pulls the string with a force rising smoothly to pF
 * over pT seconds, through the weights PLK (where and how wide it holds the string, at what angle), then lets it
 * go; while it holds the string it also damps it (touch, 1/s). Damping: per string a rate (1/s) that the
 * fretting hand and the palm set (`damp` events: dv), applied implicitly, so any rate is stable.
 */
export const hands = (a) => {
  const P = a.parts;
  return {
    perMode: { PLK: 'state' }, arrays: [{ name: 'PLKn', kind: 'state', size: (c) => c.M, next: true }],
    params: ['touch'],
    states: P.flatMap((p) => [`tp_${p}`, `fp_${p}`, `tr_${p}`, `dm_${p}`]),
    s1: P.map((p) => `var g_${p} = 0.0; var tc_${p} = 0.0;
if (tp_${p} < tr_${p}) { let x = tp_${p} / tr_${p}; g_${p} = fp_${p}*x*x*(3.0 - 2.0*x); tc_${p} = touch; }
tp_${p} += h;`).join('\n'),
    p2: { force: Object.fromEntries(P.map((p) => [p, `@PLK*g_${p}`])) },
    p3: { post: Object.fromEntries(P.map((p) => [p, `let kd = (dm_${p} + tc_${p})*h; un_ = (un_ + kd*@up) / (1.0 + kd);`])) },
    events: {
      pluck: {
        args: ['str', 'pF', 'pT'],
        s: P.map((p, i) => `if (${sel(i)}) { tp_${p} = 0.0; fp_${p} = pF; tr_${p} = pT; }`).join('\n'),
        mode: Object.fromEntries(P.map((p, i) => [p, `if (${sel(i)}) { @PLK = PLKn[i]; }`])),
      },
      damp: { args: ['str', 'dv'], s: P.map((p, i) => `if (${sel(i)}) { dm_${p} = dv; }`).join('\n') },
    },
  };
};

/** A magnetic pickup: the strings' velocity over its poles, sum PU_i a_i'. */
export const magneticPickup = () => ({
  p3: { acc: ['pk'], mode: { '*': 'pk += @PU*(@un - @u);' } },
  s3: 'let pickup = pk / h;',
});

/** A string instrument: one part per string (named by its string), its hands, tension modulation, its pickups. */
export function stringAssembly(id, parts, maxModes = 1024) {
  return assemble({
    id, parts, maxModes,
    components: [
      tunable(['K1', 'K2', 'UD', 'UDH', 'LAM', 'PU']),
      hands,
      tensionModulation(Object.fromEntries(parts.map((p) => [p, `beta_${p}`]))),
      magneticPickup(),
    ],
    outputs: ['pickup'],
    out: 'let out_pickup = pickup;',
  });
}
export const BASS_PARTS = ['E', 'A', 'D', 'G'];
export const BASS = stringAssembly('bass', BASS_PARTS);
export const GUITAR_PARTS = ['E', 'A', 'D', 'G', 'B', 'e'];
export const GUITAR = stringAssembly('guitar', GUITAR_PARTS);
