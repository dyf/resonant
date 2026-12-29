/**
 * The step of the drums with two heads: the kick and toms, and the snare, which has wires on its bottom head and is heard off
 * the floor too. A program (src/lang/program.js). runtime/src/drum_model.cpp gives its numbers and drum_engine.cpp plays it.
 *
 * Both heads are lists of modes, each with its own exact frequency and decay (step2). A sample is:
 *
 *   the heads as they are     the air they push, and how far they are stretched
 *   the air                   in the shell and in the room, and how it pushes the heads; the snare's wires push the bottom one
 *   the heads, left alone     a step on, with all that is known by now
 *   the beater, the stretch   what each does within the step, solved with how the head gives way under it
 *   the heads as they end     and what the mics hear of it
 */
import { program } from '../lang/program.js';
import { wires } from './wires.js';

/** The snare wires: how many, and the points along each that can touch the head (as runtime/include/resonant/drum.hpp has them). */
const WIRES = 20, POINTS = 28, ROWS = (WIRES / 2) * 4 * Math.ceil(POINTS / 8);   // ROWS: a quarter of the points, in whole vectors

const HEADS = [{ head: 'batter', from: '0', to: 'e0', beta: 'betaB' }, { head: 'reso', from: 'e0', to: 'e1', beta: 'betaR' }];
const heads = (code) => HEADS.map(code).join('\n');

const drum = (id, { snare = false, maxModes = 2048 } = {}) => program({
  id, maxModes,
  counts: ['M', 'e0', 'e1', 'NC', 'nnz', ...(snare ? ['QP', 'NV', 'ce0', 'ce1', 'ce2', 'nFQ', 'nGG', 'nWR', 'nWV', 'nWS', 'nWP', 'FDL'] : []), 'DLEN'],
  params: [
    'h', 'Mm', 'Rm', 'Mf', 'Rf', 'Cf',                 // the room
    ...(snare ? ['wim', 'wkc', 'wdck', 'wloss', 'wbend', 'wset'] : []),   // the wires
    'mb', 'Kb', 'pb', 'lb', 'foot', 'leg', 'back',     // the beater: its mass, its face, the foot behind it
    'gTop', 'micKeep', 'eps', 'stretch', 'betaB', 'betaR', 'gFront', 'shade',
  ],
  states: [
    'UMm', 'UMf0', 'UMf1', 'Qf0', 'Qf1', 'zb', 'vb', 'hold', 'push', 'dprev', 'Fc', 'wm1', 'wm2', 'xm1',
    ...(snare ? ['fm1', 'fm2', 'fx1', 'fpos'] : []), 'mx', 'my1', 'my2',
    'r_batter', 'r_reso', 'UnPrev', 'UfPrev', 'round', 'dpos',
  ],
  arrays: {
    // the heads' modes: motion; what each moves of the air, gives the beater, sends the close mic; how it stretches the head
    K1: 'f M', K2: 'f M', UD: 'f M', UDH: 'f M', u: 'state f M', up: 'state f M',
    VOL: 'f M', KIN: 'state f M', TOP: 'state f M', TOS: 'state f M', LAM: 'f M', F_: 'state f M',
    // the shell's air: modes, what they send the mic, and their hold on the heads (a sparse matrix, in rows)
    CW: 'f NC', B1: 'f NC', B2: 'f NC', CUDH: 'f NC', OUT: 'f NC', val: 'f nnz', rowPtr: 'i NC+1', col: 'i nnz',
    q: 'state f NC', qp: 'state f NC', z: 'state f NC',
    ...(snare ? {
      FQ: 'f nFQ', GG: 'f nGG', GS: `f QP+${ROWS - (WIRES / 2) * (POINTS / 2)}`, WV: 'f nWV', WC: 'f nWR', WP: 'f nWR',
      w0: 'state f nWS', w1: 'state f nWS', wd: 'state f nWP',   // the wires now and a step ago, their ends with them; how deep each point was
    } : {}),
    KINn: 'state f M', TOPn: 'state f M', TOSn: 'state f M',   // the next stroke's KIN, TOP and TOS
    ...(snare ? { fbuf: 'state f FDL' } : {}), dbuf: 'state f DLEN',   // on their way: to the mic off the floor, and round the shell
  },
  outputs: ['inside', 'front'],
  ...(snare ? { c: { wires: wires({ WIRES, POINTS }) } } : {}),

  events: {
    // sV: its speed; sHold: a push held after it; land: it lands somewhere new
    stroke: { args: ['sV', 'sHold', 'land'], code: `
      vb = sV; hold = sHold;
      if (sV > 0.0) { push = foot; }
      if (land > 0.5) { over (i : 0 .. e0) { KIN[i] = KINn[i]; TOP[i] = TOPn[i]; TOS[i] = TOSn[i]; } }
      var at = 0.0; var now = 0.0; var was = 0.0; var late = 0.0;
      over (i : 0 .. e0) { at += KIN[i]*u[i]; now += TOP[i]*u[i]; was += TOP[i]*up[i]; late += TOS[i]*u[i]; }
      // it starts at most 1 mm off the head, and never in it, wherever its ringing has it now
      zb = min(max(zb, at - 0.001), at); dprev = zb - at;
      // and the mic's last readings are read anew (else a jump)
      if (land > 0.5) { wm1 = now; wm2 = was; xm1 = late; }
    ` },
    release: { args: [], code: 'hold = 0.0;' },
  },

  step: `
    // the heads as they are: the air each has moved, and how far it is stretched
    ${heads(({ head, from, to }) => `
    var U_${head} = 0.0; var G_${head} = 0.0;
    over (i : ${from} .. ${to}) { U_${head} -= VOL[i]*(u[i] - up[i]); G_${head} += LAM[i]*u[i]*u[i]; }`)}

    // the air in the shell, squeezed by both heads, pushes back on them
    for (k : 0 .. NC) {
      var s = 0.0;
      for (o : rowPtr[k] .. rowPtr[k + 1]) { s += val[o]*u[col[o]]; }
      z[k] = s;
      let p = CW[k]*q[k] + s;
      for (o : rowPtr[k] .. rowPtr[k + 1]) { F_[col[o]] -= val[o]*p; }
    }
    ${snare ? 'call wires;   // and the wires push the bottom head' : ''}

    let vel_batter = U_batter / h; let vel_reso = U_reso / h;

    // the room: a mass beside a resistance on what both heads push out together, and on each face a mass beside a
    // resistance and a spring (the resistance ~ w^4 at low frequency, rho c / area above ka ~ 1)
    let both = Rm*(vel_batter + vel_reso - UMm); UMm += h*both/Mm;
    let pb0 = Rf*(vel_batter - UMf0) + Qf0/Cf; UMf0 += h*pb0/Mf; Qf0 += h*(vel_batter - UMf0);
    let pb1 = Rf*(vel_reso - UMf1) + Qf1/Cf; UMf1 += h*pb1/Mf; Qf1 += h*(vel_reso - UMf1);
    let pr_batter = both + pb0; let pr_reso = both + pb1;

    // how hard each head's stretching pulls it back (below)
    ${heads(({ head, beta }) => `let c_${head} = 4.0*${beta}*G_${head} / sqrt(2.0*(${beta}*G_${head}*G_${head} + eps));`)}

    // the heads a step on, but for the beater and their stretching (F_ holds them); and how each would give way to those
    var hit = 0.0; var gives = 0.0; var shared = 0.0;   // the head under the beater, how it gives, and with the stretch
    ${heads(({ head, from, to }) => `
    var pull_${head} = 0.0; var ease_${head} = 0.0;
    over (i : ${from} .. ${to}) {
      let next = step2(u[i], up[i], K1[i], K2[i], UDH[i]*(VOL[i]*pr_${head} + F_[i]));
      F_[i] = next;
      let g = c_${head}*LAM[i]*u[i];
      pull_${head} += g*(next - up[i]); ease_${head} += UD[i]*g*g;${head === 'batter' ? `
      hit += KIN[i]*next; gives += KIN[i]*UDH[i]*KIN[i]; shared += g*UDH[i]*KIN[i];` : ''}
    }`)}

    // the beater: F = K d^p (1 + lam d'), d how far it is into the head, both at the step's end: d(F) = d0 - give F (Newton's steps,
    // kept between what is too little and what is too much), so a stiff face on a tight head cannot destabilise the step
    let on = hold + push; let d0 = zb + h*vb + h*h*on/mb - hit; let give = gives + h*h/mb;
    var P = 0.0;
    if (d0 > 0.0) {
      var lo = 0.0; var hi = d0 / give;
      P = 0.5*hi;
      if (Fc > 0.0 && Fc < hi) { P = Fc; }
      repeat (30) {
        let d = d0 - give*P; let rate = (d - dprev) / h; let dp = pow(max(d, 1e-30), pb - 1.0);
        let damp = max(0.0, 1.0 + lb*rate);
        let off = P - Kb*dp*d*damp;
        if (off > 0.0) { hi = P; } else { lo = P; }
        var to = P - off / (1.0 + Kb*(pb*dp*damp + dp*d*lb/h)*give);
        if (!(to > lo && to < hi)) { to = 0.5*(lo + hi); }
        let by = abs(to - P);
        let near = 1e-6*P + 1e-9;
        P = to;
        if (by <= near) { break; }
      }
    }
    Fc = P; dprev = d0 - give*Fc;
    // the leg behind it takes no more in a step than the beater's motion (mb/h), and catches it back m off the head
    var drag = 0.0;
    if (hold > 0.0) { drag = min(150.0, mb/h)*vb; } else if (push > 0.0) { drag = min(leg, mb/h)*vb; }
    vb += (on - Fc - drag) / mb * h; zb += vb*h;
    if (hold == 0.0 && zb < -back && vb < 0.0) { vb = 0.0; }

    // each head's stretching: V = beta G^2, r ~ sqrt(2 V) carried as its own state, so its energy can only fall however hard it is
    // hit; the skin resists being stretched too (stretch = 1 + 2 s / h), solved with the step
    ${heads(({ head }) => `
    let gy_${head} = pull_${head}${head === 'batter' ? ' + shared*Fc' : ''} - r_${head}*ease_${head}; let by_${head} = gy_${head} / (4.0 + stretch*ease_${head});
    let taut_${head} = r_${head} + stretch*by_${head};
    r_${head} = max(0.0, r_${head} + 0.5*(gy_${head} - stretch*by_${head}*ease_${head}));`)}

    // the heads as they end, and what a mic close over the batter hears of it (Rayleigh's integral; TOS: with the time it takes)
    var wm = 0.0; var xm = 0.0;${snare ? ' var fm = 0.0; var fx = 0.0;' : ''}
    ${heads(({ head, from, to }) => `
    over (i : ${from} .. ${to}) {
      let next = F_[i] ${head === 'batter' ? '+ UDH[i]*KIN[i]*Fc ' : ''}- UD[i]*c_${head}*LAM[i]*u[i]*taut_${head};
      up[i] = u[i]; u[i] = next; F_[i] = 0.0;${head === 'batter' ? `
      wm += TOP[i]*next; xm += TOS[i]*next;` : snare ? `
      fm += TOP[i]*next; fx += TOS[i]*next;` : ''}
    }`)}
    let top = (wm - 2.0*wm1 + wm2) / (h*h) + (xm - xm1) / h; wm2 = wm1; wm1 = wm; xm1 = xm;
    ${snare ? `
    // the bottom head faces the floor: the same mic hears it off that, FDL samples late. The wires' buzz comes to it this way
    let below = (fm - 2.0*fm1 + fm2) / (h*h) + (fx - fx1) / h; fm2 = fm1; fm1 = fm; fx1 = fx;
    let bounce = fbuf[idx(fpos)];
    fbuf[idx(fpos)] = below;
    fpos += 1.0;
    if (fpos >= f(FDL)) { fpos = 0.0; }
    let close = gTop*(top + bounce);` : 'let close = gTop*top;'}

    // the shell's air a step on; the mic in it hears its pressure as this step found it (the two terms all but cancel: read a
    // step apart, they left a hum that grew with the step, and jumped when the rate changed)
    var pin = 0.0;
    over (k : 0 .. NC) {
      let next = B1[k]*q[k] - B2[k]*qp[k] - CUDH[k]*CW[k]*z[k];
      pin += OUT[k]*(CW[k]*q[k] + z[k]);
      qp[k] = q[k]; q[k] = next;
    }
    // that mic's diaphragm stands on a spring and the air behind it leaks round: it loses what is slower than some 40 Hz
    let heard = pin + close;
    var inside = heard;
    if (micKeep < 1.0) { let y = micKeep*(my1 + heard - mx); inside = micKeep*(my2 + y - my1); my1 = y; my2 = inside; }
    mx = heard;

    // far in front: both heads push the air out; the near one looks away, and only its rim's share bends round the shell (shade),
    // DLEN samples late
    let near = (vel_batter - UnPrev) / h; let far = (vel_reso - UfPrev) / h;
    UnPrev = vel_batter; UfPrev = vel_reso;
    let late = dbuf[idx(dpos)];
    round += shade*(near - round);
    dbuf[idx(dpos)] = round;
    dpos += 1.0;
    if (dpos >= f(DLEN)) { dpos = 0.0; }

    out_inside = inside;
    out_front = gFront*(far + late) + close;
  `,
  // what has all but died away is let go (numbers this small are slow)
  after: 'over (i : 0 .. M) { if (abs(u[i]) < 1e-20 && abs(up[i]) < 1e-20) { u[i] = 0.0; up[i] = 0.0; } }',
});

export const DRUM = drum('drum2');
export const SNARE = drum('snare2', { snare: true, maxModes: 4096 });
