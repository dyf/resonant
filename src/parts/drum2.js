/**
 * The two-head drum (kick, toms) as an assembly: a batter head and a resonant head (modal parts), the air in the
 * shell between them, the room outside, a beater or stick on the batter, tension modulation on both heads, and
 * three mics (inside; close over the batter; far in front). kickModel (runtime/src/kick.cpp) gives its numbers.
 */
import { assemble } from './assembly.js';
import { volumeVelocity, room, shellAir, contact, closeMic, floorMic, wires, mic, farMic, tensionModulation, NC_MAX, NCH_MAX, NNZ_MAX } from './components.js';
import { MMAX } from './assembly.js';

/** The snare wires: how many, and the points along each that can touch the head (as runtime/include/resonant/kick.hpp has them). */
const WIRES = 20, POINTS = 28;

export const DRUM2 = assemble({
  id: 'drum2',
  parts: ['batter', 'reso'],
  components: [
    volumeVelocity(['batter', 'reso']),
    room(['batter', 'reso']),
    shellAir(),
    contact({ part: 'batter' }),
    closeMic({ part: 'batter' }),
    mic('pin + gTop*top'),
    tensionModulation({ batter: 'betaB', reso: 'betaR' }, { friction: true }),
    farMic({ near: 'batter', far: 'reso' }),
  ],
  outputs: ['inside', 'front'],
  out: 'let out_inside = inside; let out_front = front + gTop*top;',
});

/** The snare: the same drum with wires on its bottom head, heard off the floor too. On the CPU only: a GPU workgroup can't read the wires' tables fast enough. */
export const SNARE2 = assemble({
  id: 'snare2',
  parts: ['batter', 'reso'],
  components: [
    volumeVelocity(['batter', 'reso']),
    room(['batter', 'reso']),
    shellAir(),
    wires({ WIRES, POINTS }),
    contact({ part: 'batter' }),
    closeMic({ part: 'batter' }),
    floorMic({ part: 'reso' }),
    mic('pin + gTop*(top + bounce)'),
    tensionModulation({ batter: 'betaB', reso: 'betaR' }, { friction: true }),
    farMic({ near: 'batter', far: 'reso' }),
  ],
  maxModes: 4096,
  outputs: ['inside', 'front'],
  out: 'let out_inside = inside; let out_front = front + gTop*(top + bounce);',
});

export const DLEN_MAX = 256;
/** The largest model a GPU slot is laid out for. */
export const DRUM2_CAP = { M: MMAX, e0: MMAX, e1: MMAX, NC: NC_MAX, NCH: NCH_MAX, nnz: NNZ_MAX, DLEN: DLEN_MAX };

/** The states that carry over when a drum is retuned (the rest restart): all of them. */
export const DRUM2_CARRY = ['r_batter', 'r_reso', 'UMm', 'UMf0', 'UMf1', 'Qf0', 'Qf1', 'zb', 'vb', 'hold', 'push', 'dprev', 'UnPrev', 'UfPrev', 'wm1', 'wm2', 'xm1', 'Fc', 'mx', 'my1', 'my2', 'round'];
