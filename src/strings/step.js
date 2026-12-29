/**
 * The step of the bass and the guitar, a program (src/lang/program.js). runtime/src/strings.cpp gives its numbers and plays it.
 *
 * A string is a list of modes, each with its own exact frequency and decay (step2): first its swing up and down (to v), then
 * its swing along the body (to e). A sample is:
 *
 *   the hands and the bridge    what pulls each string: a finger plucking it or bending it, and the others through the bridge
 *   the strings, left alone     a step on, with all that
 *   the frets                   push back on a string that swings into them
 *   the stretch                 a string that swings wide is longer, so tighter: solved with the step
 *   the strings as they end     damped by the hands, and heard by the two pickups
 *
 * The host works out a string's tables for a fret (K1 ... PB) and writes them beside those in use (K1n ... PBn); a `tune` event
 * switches one string to them at its sample, keeping its motion (a hammer-on, a slide's step, a new note on a ringing
 * string). A `pluck` switches its plucking weights the same way.
 */
import { program } from '../lang/program.js';
import { BASS_NECK, GUITAR_NECK } from './necks.js';

const TOUCH = 4, SWEEPS = 12, MARGIN = 1.7;   // the frets a string is solved on at once, and how often; the margin: G is the step's start's

/** A neck's step: its strings (names), how many frets past the one it is stopped at a string can meet, whether the bridge gives. */
function strings(id, { strings: names, reach }, { bridge = false, maxModes = 1024 } = {}) {
  const S = names.map((s, k) => ({ s, k, from: k ? `e${k - 1}` : '0', v: `v${k}`, to: `e${k}` }));
  const each = (code) => S.map(code).join('\n');
  const all = (code) => S.flatMap(({ s }) => code(s));
  /** For the string an event is for (str). */
  const its = (code) => each((x) => `if (str == ${x.k}.0) { ${code(x)} }`);
  const TABLES = ['K1', 'K2', 'UD', 'UDH', 'LAM', 'PA', 'PB', ...(bridge ? ['BR'] : [])];
  const now = (names) => names.map((n) => `${n}[i] = ${n}n[i];`).join(' ');

  return program({
    id, maxModes,
    counts: ['M', ...S.map((x) => x.to), 'NZ', 'ZS', 'NF', ...S.map((x) => x.v)],
    params: [
      'h', 'touch',                                                     // the step; how a finger on a string damps it (1/s)
      'bendA', 'vibC', 'vibS', ...(bridge ? ['give'] : []),             // how fast a bend comes, the vibrato's turn a step; the bridge's give (m/N)
      'Kf', 'relief', ...all((s) => [`nzo_${s}`]),                      // the frets' stiffness, the neck's bow, each string's norm
      'eps', ...all((s) => [`beta_${s}`]),                              // the stretch
      'off', 'pole2', ...all((s) => [`dist_${s}`, `mg_${s}`]),          // the pickups' poles: beside the string, their size; under it, its steel
    ],
    states: [
      ...all((s) => [`tp_${s}`, `fp_${s}`, `tr_${s}`, `ts_${s}`, `dm_${s}`]),   // a pluck: how long ago, its force, its rise and its slip (s); the damping
      'vc', 'vs', ...all((s) => [`bt_${s}`, `bT_${s}`, `vd_${s}`, `vdT_${s}`]),       // the vibrato's turn; a bend's tension and the vibrato's depth, now and to be (N)
      ...all((s) => [`fr_${s}`, `act_${s}`, `mx_${s}`, `lim_${s}`, `nz_${s}`]),       // its fret, its action (m), its pickups' blend; the swing that could meet a fret
      ...all((s) => [`r_${s}`]),                                                      // the stretch
      ...all((s) => [`yao_${s}`, `zao_${s}`, `ybo_${s}`, `zbo_${s}`]),                // where it last was over the two pickups, up and along
    ],
    arrays: {
      // the modes: motion, how each stretches the string, is seen by the pickups, pulls the bridge, is plucked
      K1: 'state f M', K2: 'state f M', UD: 'state f M', UDH: 'state f M', u: 'state f M', up: 'state f M', LAM: 'state f M',
      PA: 'state f M', PB: 'state f M', ...(bridge ? { BR: 'state f M' } : {}), PLK: 'state f M', F_: 'state f M',
      ...Object.fromEntries([...TABLES, 'PLK'].map((n) => [`${n}n`, 'state f M'])),   // the next of each
      // the frets: the modes' shapes at them (rows of NZ), the action's share of the gap and the bow's; for the margin; a string's norm
      SZ: 'f ZS', FH: 'f NF', QF: 'f NF', FR: 'f NF+1', BF: 'f NF+1', NW: 'f NF+1',
    },
    outputs: ['pickup'],

    events: {
      // str: which string. The fret it is stopped at, its action (m), the pickups' blend
      tune: { args: ['str', 'fr', 'act', 'mx'], code: its(({ s, from, v, to }) => `
        fr_${s} = fr; act_${s} = act; mx_${s} = mx; nz_${s} = nzo_${s}*NW[idx(fr)]; lim_${s} = 1e30;
        for (a : 0 .. ${reach}) {
          if (idx(fr) + a < NF) { let gap = act*FH[a] + relief*FR[idx(fr) + a + 1]; lim_${s} = min(lim_${s}, gap*gap/(BF[idx(fr)]*QF[a])); }
        }
        over (i : ${from} .. ${to}) { ${now(TABLES)} }
        // where it is over the pickups is read anew with its new weights (no jump in the flux)
        var ya = 0.0; var yb = 0.0; var za = 0.0; var zb = 0.0;
        over (i : ${from} .. ${v}) { ya += PA[i]*u[i]; yb += PB[i]*u[i]; }
        over (i : ${v} .. ${to}) { za += PA[i]*u[i]; zb += PB[i]*u[i]; }
        yao_${s} = ya; zao_${s} = za; ybo_${s} = yb; zbo_${s} = zb;`) },
      // its force (N), the seconds it rises over, and those the string slips off over
      pluck: { args: ['str', 'pF', 'pT', 'pS'], code: its(({ s, from, to }) => `
        tp_${s} = 0.0; fp_${s} = pF; tr_${s} = pT; ts_${s} = pS;
        over (i : ${from} .. ${to}) { ${now(['PLK'])} }`) },
      // the fretting hand's and the palm's (1/s)
      damp: { args: ['str', 'dv'], code: its(({ s }) => `dm_${s} = dv;`) },
      // a bend's tension and the vibrato's depth (N)
      bend: { args: ['str', 'bT', 'vT'], code: its(({ s }) => `bT_${s} = bT; vdT_${s} = vT;`) },
    },

    step: `
      // the strings as they are: how far each is stretched${bridge ? ', and its pull on the bridge' : ''}
      ${each(({ s, from, to }) => `var G_${s} = 0.0;${bridge ? ` var br_${s} = 0.0;` : ''}
      over (i : ${from} .. ${to}) { G_${s} += LAM[i]*u[i]*u[i];${bridge ? ` br_${s} += BR[i]*u[i];` : ''} }`)}

      // the vibrato: one turning hand for all the strings, kept on the unit circle
      let turned = vc*vibC - vs*vibS; let beside = vc*vibS + vs*vibC; let unit = 1.5 - 0.5*(turned*turned + beside*beside);
      vc = turned*unit; vs = beside*unit;
      ${each(({ s }) => `
      // ${s}: a finger (or pick) pulls it with a force that rises smoothly, then lets it slip, and damps it while it holds it
      var pull_${s} = 0.0; var held_${s} = 0.0;
      if (tp_${s} < tr_${s}) { let x = tp_${s}/tr_${s}; pull_${s} = fp_${s}*x*x*(3.0 - 2.0*x); held_${s} = touch; }
      else if (tp_${s} < tr_${s} + ts_${s}) { let x = 1.0 - (tp_${s} - tr_${s})/ts_${s}; pull_${s} = fp_${s}*x*x*(3.0 - 2.0*x); held_${s} = touch*x; }
      tp_${s} += h;
      let kd_${s} = (dm_${s} + held_${s})*h; let ki_${s} = 1.0/(1.0 + kd_${s});
      // a bend glides to its tension, and pulls every mode up as more tension does (a force -dT LAM a)
      bt_${s} += (bT_${s} - bt_${s})*bendA; vd_${s} += (vdT_${s} - vd_${s})*bendA; let dT_${s} = bt_${s} + vd_${s}*vs;`)}
      ${bridge ? `
      // the bridge gives a little to the force on it, which moves the other strings' ends: by the same weights both ways, so it
      // passes energy between strings and makes none (its effect on the string itself is in its pitch and losses, as measured)
      let bridge = ${S.map(({ s }) => `br_${s}`).join(' + ')};` : ''}

      // the strings a step on, but for the frets and their stretching (F_ holds them)
      ${each(({ s, from, to }) => `
      let c_${s} = 4.0*beta_${s}*G_${s}/sqrt(2.0*(beta_${s}*G_${s}*G_${s} + eps));${bridge ? ` let give_${s} = give*(bridge - br_${s});` : ''}
      var on_${s} = 0.0; var ease_${s} = 0.0;
      over (i : ${from} .. ${to}) {
        let next = step2(u[i], up[i], K1[i], K2[i], UDH[i]*(PLK[i]*pull_${s} - dT_${s}*LAM[i]*u[i]${bridge ? ` + BR[i]*give_${s}` : ''}));
        F_[i] = next;
        let g = c_${s}*LAM[i]*u[i];
        on_${s} += g*(next - up[i]); ease_${s} += UD[i]*g*g;
      }`)}
      ${each((x) => frets(x, reach))}

      // each string's stretching: V = beta G^2, r ~ sqrt(2 V) carried as its own state, so its energy can only fall however hard it is
      // plucked; then the strings as they end, damped by the hands (whatever the rate, it is stable), and where the pickups see them
      ${each(({ s, from, v, to }) => {
    const end = `let free = F_[i] - UD[i]*c_${s}*LAM[i]*u[i]*taut_${s}; let next = (free + kd_${s}*up[i])*ki_${s}; up[i] = u[i]; u[i] = next; F_[i] = 0.0;`;
    return `
      let gy_${s} = on_${s} - r_${s}*ease_${s}; let by_${s} = gy_${s}/(4.0 + ease_${s}); let taut_${s} = r_${s} + by_${s};
      r_${s} = max(0.0, r_${s} + 0.5*(gy_${s} - by_${s}*ease_${s}));
      var ya_${s} = 0.0; var yb_${s} = 0.0; var za_${s} = 0.0; var zb_${s} = 0.0;
      over (i : ${from} .. ${v}) { ${end} ya_${s} += PA[i]*next; yb_${s} += PB[i]*next; }
      over (i : ${v} .. ${to}) { ${end} za_${s} += PA[i]*next; zb_${s} += PB[i]*next; }`;
  })}

      // two magnetic pickups: a pole's flux through the string falls with their distance, 1/(r^2 + pole^2)^(3/2), r from how high the string
      // is over the pole and how far beside it; the coil makes a voltage of how fast that changes. So a wide swing sounds
      // brighter, and the swing along the body is heard only where the string is not over the pole's middle
      var flux = 0.0;
      ${each(({ s }) => [['a', `(1.0 - mx_${s})`], ['b', `mx_${s}`]].map(([p, blend]) => `
      { let up_ = dist_${s} + 0.5*(y${p}_${s} + y${p}o_${s}); let by = off + 0.5*(z${p}_${s} + z${p}o_${s}); let r2 = up_*up_ + by*by + pole2;
        flux += ${blend}*mg_${s}*(up_*(y${p}_${s} - y${p}o_${s}) + by*(z${p}_${s} - z${p}o_${s}))/(r2*r2*sqrt(r2)); }`).join('') + `
      yao_${s} = ya_${s}; zao_${s} = za_${s}; ybo_${s} = yb_${s}; zbo_${s} = zb_${s};`)}
      out_pickup = flux;
    `,
    // what has all but died away is let go (numbers this small are slow)
    after: 'over (i : 0 .. M) { if (abs(u[i]) < 1e-20 && abs(up[i]) < 1e-20) { u[i] = 0.0; up[i] = 0.0; } }',
  });
}

/**
 * The frets, for one string: swinging wide enough (a hard pluck, a slap, a low action) it meets any of the reach frets past the
 * one it is stopped at, and rattles on them. The modes' shapes there are one table for every string (SZ, times the string's norm nz:
 * runtime/src/strings.cpp fretTables). A one-sided push Kf on the overlap, solved at the step's end for the deepest TOUCH of
 * them together (Gauss-Seidel sweeps, with how the string gives at and between them), so however stiff, it cannot destabilise the step.
 *
 * Most of the time no string is anywhere near a fret, and all this is skipped: by Cauchy-Schwarz the swing at a fret is at most
 * sqrt(sum SZ^2/LAM . G), G how far the string is stretched; lim is the G at which it could reach the first of them.
 */
const frets = ({ s, from, v }, reach) => `
      // ${s} on the frets
      if (${MARGIN}*G_${s} > lim_${s}) {
        let N = ${v} - ${from}; let stop = idx(fr_${s});
        var wide = 0.0;
        over (i : 0 .. N) { wide += LAM[${from} + i]*u[${from} + i]*u[${from} + i]; }
        array at[${TOUCH}] = 0; array deep[${TOUCH}] = 0.0; var met = 0;   // the deepest overlaps: which fret, how deep (m), how many
        for (a : 0 .. ${reach}) {
          if (stop + a < NF) {
            let gap = act_${s}*FH[a] + relief*FR[stop + a + 1];
            if (${MARGIN}*wide*BF[stop]*QF[a] > gap*gap) {
              var y = 0.0;
              over (i : 0 .. N) { y += SZ[a*NZ + i]*F_[${from} + i]; }
              let in = -(nz_${s}*y + gap);
              if (in > 0.0) {
                if (met < ${TOUCH}) { at[met] = a; deep[met] = in; met += 1; }
                else {
                  var least = 0;
                  for (k : 1 .. ${TOUCH}) { if (deep[k] < deep[least]) { least = k; } }
                  if (in > deep[least]) { at[least] = a; deep[least] = in; }
                }
              }
            }
          }
        }
        if (met > 0) {
          array gives[${TOUCH * TOUCH}] = 0.0; array push[${TOUCH}] = 0.0;
          for (x : 0 .. met) { for (y : 0 .. x + 1) {
            var both = 0.0;
            over (i : 0 .. N) { both += SZ[at[x]*NZ + i]*SZ[at[y]*NZ + i]*UDH[${from} + i]; }
            gives[${TOUCH}*x + y] = both*nz_${s}*nz_${s}; gives[${TOUCH}*y + x] = gives[${TOUCH}*x + y];
          } }
          repeat (${SWEEPS}) { for (x : 0 .. met) {
            var left = deep[x];
            for (y : 0 .. met) { if (y != x) { left -= gives[${TOUCH}*x + y]*push[y]; } }
            push[x] = max(0.0, Kf*left/(1.0 + Kf*gives[${TOUCH + 1}*x]));
          } }
          for (x : 0 .. met) { let by = push[x]*nz_${s}; over (i : 0 .. N) { F_[${from} + i] += by*SZ[at[x]*NZ + i]*UDH[${from} + i]; } }
        }
      }`;

export const BASS = strings('bass', BASS_NECK);
export const GUITAR = strings('guitar', GUITAR_NECK, { bridge: true });
