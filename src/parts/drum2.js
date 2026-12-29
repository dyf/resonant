/**
 * The two-head drum (kick, toms) as an assembly: a batter head and a resonant head (modal parts), the air in the
 * shell between them, the room outside, a beater or stick on the batter, tension modulation on both heads, and
 * three mics (inside; close over the batter; far in front). drumModel (runtime/src/drum_model.cpp) gives its numbers.
 */
import { assemble } from './assembly.js';
import { volumeVelocity, room, shellAir, contact, closeMic, floorMic, wires, mic, farMic, tensionModulation } from './components.js';

/** The snare wires: how many, and the points along each that can touch the head (as runtime/include/resonant/drum.hpp has them). */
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

/** The snare: the same drum with wires on its bottom head, heard off the floor too. */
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
