/**
 * The piano's step (runtime/include/resonant/piano.hpp has its physics; runtime/src/piano.cpp sets it up and plays
 * it), in the neutral language (src/lang/neutral.js), a program (src/parts/program.js).
 *
 * Everything meets at nine nodes, where the bridges are joined to the soundboard. A sample is:
 *
 *   every tone alone           each overtone a step on, and its pull on the nodes beside its key
 *   the hammers                each one's push on its strings, found within the step (the felt pushes back harder than in proportion)
 *   the strings lengthwise     the strings struck lately stretch as they swing, and pull on the bridge so too
 *   the board, then the join   the board alone; the nodes' move, that satisfies both; and what it leaves the board
 *
 * What it leaves the strings is taken at the next sample's start (once through the tones a sample, not twice), or
 * after the run's last.
 *
 * The rows are the 88 keys, then the lengths behind the bridge: a row's strings swing as LINES lines of LEN tones each, from AT, of which the first ACT
 * still sound (both by the eight). All of that changes between runs, as keys are struck and fall silent.
 */
import { program } from '../parts/program.js';

export const NODES = 9, LONG = 8, STRETCH = 96;   // nodes; lengthwise modes a string; the tones that stretch it

export const PIANO = program({
  id: 'piano',
  counts: ['K', 'Q', 'H', 'KN', 'S'],   // rows, the board's modes, hammers, the knock's samples, strings that stretch
  params: { h: 'd', h2: 'd', loss: 'd', lever: 'd' },   // s, s^2; the felt's loss; the lengthwise pull's lever on the bridge
  states: { wasM: 'd', wasS: 'd' },
  arrays: {
    // rows
    AT: 'i', LEN: 'i', LINES: 'i', ACT: 'i', NODE: 'i', SHARE: 'd',   // SHARE: of the first of its two nodes
    // tones: displacement, its change a step; what sets them back, and slows them; their share of the bridge
    U: 'state f', V: 'state f', K1: 'f', K2: 'f', C: 'f',
    HIT: 'f', SH: 'f', KN_: 'f',   // as the hammer sees them; what its push does to them; their slope
    // hammers: their first tone, tones a line and lines struck, node and share; where in the knock they are, how fast they were; their place in FRAME
    HAT: 'i', HLEN: 'i', HSTR: 'i', HNODE: 'i', HSHARE: 'd', HAGE: 'i', HSPEED: 'f', HFR: 'i',
    HKG: 'd', HK: 'd', HP: 'd', HGS: 'd', HCS: 'd',       // its weight; the felt; how its push eases itself, and what the bridge gets of it at once
    HON: 'state f', HEAD: 'state d', HV: 'state d', HF: 'state d',
    // strings that stretch: first tone, tones; node and share; what the slopes give; three values a lengthwise mode; sign and pitch
    LAT: 'i', LM: 'i', LNODE: 'i', LSHARE: 'd', LEA: 'd', LN2: 'd', LK0: 'd', LMODE: 'd', LSIGN: 'd',
    SLOPE: 'state f', GL: 'state d', GV: 'state d',
    // the board: motion; the nodes on it, and pushes on them; the knock's place, a hammer's push through the frame; the mics
    BQ: 'state f', BR: 'state f', BK1: 'f', BK2: 'f', PH: 'f', PG: 'f', KON: 'f', FRAME: 'f', PUSH: 'state f', KNOCK: 'f',
    MA: 'f', MB: 'f', SA: 'f', SB: 'f',
    PHI: 'd', WEIGHT: 'd', INV: 'd',   // node by node: how the board gives; the weight there; the join, solved
  },
  outputs: ['mid', 'side'],
  before: `
    array Y2[9] = d(0.0);     // the nodes' last move
  `,
  step: `
    sum pull[9] = d(0.0);     // on the nodes, by what swings
    sum F[9] = d(0.0);        // and what pushes them
    var go = 0.0;
    if (t > 0) { go = 1.0; }

    // every tone alone
    for (k : 0 .. K) {
      let a = NODE[k]; let x = SHARE[k]; let act = ACT[k];
      let y = f(x*Y2[a] + (1.0 - x)*Y2[a + 1]);
      sum got = 0.0;
      for (l : 0 .. LINES[k]) {
        let at = AT[k] + l*LEN[k];
        over (i : at .. at + act by 8) {
          let v = V[i] - C[i]*y;               // the last sample's end
          let u = U[i] + v*go;
          let g = -(K1[i]*u) - K2[i]*v;
          U[i] = u; V[i] = v + g;
          got += C[i]*g;
        }
      }
      pull[a] += x*got; pull[a + 1] += (1.0 - x)*got;
    }
    if (H > 0) { over (i : 0 .. Q by 8) { PUSH[i] = 0.0; } }
    gather;

    // the hammers: how far each string's felt is squeezed now, and would be next without a push
    over (m : 0 .. H) {
      let S = HSTR[m];
      if (HON[m] > 0.5) {
        let heavy = h2/HKG[m];
        array now[3] = d(0.0); array next[3] = d(0.0); array gives[3] = d(1.0);
        var most = d(-1.0);
        for (a : 0 .. S) {
          let at = HAT[m] + 2*a*HLEN[m];
          var us = 0.0; var vs = 0.0;
          for (i : at .. at + HLEN[m] by 8) { us += HIT[i]*U[i]; vs += HIT[i]*V[i]; }
          now[a] = HEAD[m] - d(us);
          next[a] = HEAD[m] + HV[m] - d(us) - d(vs);
          gives[a] = HGS[3*m + a] + heavy;
          most = max(most, now[a]);
        }
        // the felt pushes less as it moves the string, and one hammer pushes them all
        for (turn : 0 .. 6) {
          var top = d(0.0); var moved = d(0.0);
          for (a : 0 .. S) {
            var rest = d(0.0);
            for (o : 0 .. S) { if (o != a) { rest += HF[3*m + o]; } }
            let free = next[a] - heavy*rest; let was = HF[3*m + a];
            var lo = d(0.0); var hi = max(0.0, (free + now[a])/gives[a]);   // at hi the felt is no longer squeezed
            var P = min(was, hi);
            if (hi <= 1e-6) { P = 0.0; }
            else {
              repeat (30) {   // Newton's steps, kept between what is too little and what is too much
                let D = free - gives[a]*P; let half = 0.5*(D + now[a]); let rate = 1.0 + loss*(D - now[a])/h;
                var push = d(0.0); var slope = d(0.0);
                if (half > 0.0 && rate > 0.0) {
                  let X = HK[m]*pow(f(half), f(HP[m]));
                  push = X*rate;
                  slope = -(gives[a]*(0.5*HP[m]*push/half + X*loss/h));
                }
                if (push > P) { lo = P; } else { hi = P; }
                var to = P - (push - P)/(slope - 1.0);
                if (!(to > lo && to < hi)) { to = 0.5*(lo + hi); }
                let by = abs(to - P);
                P = to;
                if (by < 1e-7 + 1e-6*P) { break; }
              }
            }
            HF[3*m + a] = P;
            top = max(top, P);
            moved = max(moved, abs(P - was));
          }
          if (S == 1 || moved < 1e-6 + 1e-5*top) { break; }
        }
        var all = d(0.0);
        for (a : 0 .. S) { if (HF[3*m + a] > 1e-6) { all += HF[3*m + a]; } else { HF[3*m + a] = 0.0; } }
        HV[m] -= heavy*all;
        HEAD[m] += HV[m];
        if (HV[m] < 0.0 && most < -2e-3) { HON[m] = 0.0; }
      } else { for (a : 0 .. 3) { HF[3*m + a] = 0.0; } }
    }
    gather;
    for (m : 0 .. H) {
      let a = HNODE[m]; let x = HSHARE[m];
      var all = d(0.0);
      for (c : 0 .. HSTR[m]) {
        let P = HF[3*m + c]; let p = f(P); let at = HAT[m] + 2*c*HLEN[m];
        if (P > 0.0) {
          over (i : at .. at + 2*HLEN[m] by 8) { V[i] += SH[i]*p; }
          let now = P*(HCS[6*m + 2*c] + HCS[6*m + 2*c + 1]);
          pull[a] += x*now; pull[a + 1] += (1.0 - x)*now;
          all += P;
        }
      }
      // the key's knock on its bed, and what the frame passes on
      var knock = 0.0;
      if (HAGE[m] + t < KN) { knock = KNOCK[HAGE[m] + t]*HSPEED[m]; }
      let through = f(all); let at = HFR[m];
      if (knock != 0.0 || through != 0.0) { over (i : 0 .. Q by 8) { PUSH[i] += KON[i]*knock + FRAME[at + i]*through; } }
    }

    // lengthwise: twice the slopes' products
    for (s : 0 .. S) {
      let a = LNODE[s]; let x = LSHARE[s]; let at = LAT[s]; let to = 104*s;
      sum all = 0.0;
      over (i : 0 .. LM[s] by 8) { let b = KN_[at + i]*U[at + i]; SLOPE[to + i] = b; all += b*b; }
      let g = lever*LEA[s]*0.25*LN2[s];
      F[a] += x*g*all; F[a + 1] += (1.0 - x)*g*all;
    }
    gather;
    over (s : 0 .. S) {
      let at = 104*s; let a = LNODE[s]; let x = LSHARE[s]; let m = LM[s]; let n2 = LN2[s]; let k0 = LK0[s];
      var all = d(0.0);
      for (j : 0 .. 8) {
        var zz = 0.0; var ee = 0.0;
        for (i : at .. at + m by 8) { zz += SLOPE[i]*SLOPE[i + j + 1]; }
        for (i : 0 .. j) { ee += SLOPE[at + i]*SLOPE[at + j - 1 - i]; }
        let c = n2*(d(zz) + 0.5*d(ee)); let k = f(j + 1)*k0; let e = 8*s + j; let o = 3*e;
        let q = GL[e]; let v = GV[e] - LMODE[o]*q - LMODE[o + 1]*GV[e] - LMODE[o + 2]*k*c;
        all += LSIGN[j]*(k*q + 0.5*c);
        GV[e] = v; GL[e] = q + v;
      }
      let g = lever*LEA[s]*all;
      F[a] += x*g; F[a + 1] += (1.0 - x)*g;
    }

    // the board alone
    sum ys[9] = 0.0;
    over (i : 0 .. Q by 8) {
      let g = PUSH[i] - BK1[i]*BQ[i] - BK2[i]*BR[i];
      BR[i] += g;
      for (a : 0 .. 9) { ys[a] += PH[a*Q + i]*g; }
    }
    gather pull, F, ys;

    // the nodes, with all that hangs on them: Y2 = Y - Phi (pull + W Y2)/h^2, solved
    array R[9] = d(0.0); array fs[9] = 0.0;
    for (a : 0 .. 9) {
      R[a] = d(ys[a]);
      for (b : 0 .. 9) { R[a] += PHI[9*a + b]*(F[b] - pull[b]/h2); }
    }
    for (a : 0 .. 9) {
      var y = d(0.0);
      for (b : 0 .. 9) { y += INV[9*a + b]*R[b]; }
      Y2[a] = y;
    }
    for (a : 0 .. 9) {
      var z = pull[a];
      for (b : 0 .. 9) { z += WEIGHT[9*a + b]*Y2[b]; }
      fs[a] = f(F[a] - z/h2);
    }
    // what that leaves the board, and the mics hear: Mb on its speed, Ma on its speed's change
    sum hm = 0.0; sum hs = 0.0; sum am = 0.0; sum as = 0.0;
    over (i : 0 .. Q by 8) {
      var r = BR[i];
      for (a : 0 .. 9) { r += PG[a*Q + i]*fs[a]; }
      BR[i] = r; BQ[i] += r;
      hm += MB[i]*r; hs += SB[i]*r; am += MA[i]*r; as += SA[i]*r;
    }
    gather hm, hs, am, as;
    out_mid = f((d(hm) + d(am) - wasM)/h2);
    out_side = f((d(hs) + d(as) - wasS)/h2);
    wasM = d(am); wasS = d(as);
  `,
  after: `
    for (k : 0 .. K) {
      let a = NODE[k]; let x = SHARE[k]; let y = f(x*Y2[a] + (1.0 - x)*Y2[a + 1]);
      for (l : 0 .. LINES[k]) {
        let at = AT[k] + l*LEN[k];
        over (i : at .. at + ACT[k] by 8) { let v = V[i] - C[i]*y; V[i] = v; U[i] += v; }
      }
    }
  `,
});
