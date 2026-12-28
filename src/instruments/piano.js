import { hold, slider } from './controls.js';

/**
 * The grand piano: 88 keys' felt hammers, their strings on two bridges, a spruce soundboard and the dampers, simulated by the
 * engine (runtime/src/piano.cpp) and fitted to a recorded Yamaha C5. Played by notes and pedals; what the controls set of
 * its physical values is runtime/src/instruments.cpp pianoParams.
 */
export const piano = {
  id: 'piano', name: 'Piano', kind: 'piano', prefer: 'cpu', cpuOnly: true, cpuCost: 0.35, low: 21, keys: 88,
  gestures: ['note', 'pedal'],
  controls: [
    hold('sustain', 'Right pedal', 'Sustain', 'sustain', { latch: true, about: 'Every damper off the strings: what is played rings on, and the other strings ring along. The space bar holds it too.' }),
    hold('sostenuto', 'Middle pedal', 'Sostenuto', 'sostenuto', { latch: true, about: 'Keeps the dampers up of the keys that are down when it is pressed.' }),
    hold('soft', 'Left pedal', 'Soft', 'soft', { latch: true, about: 'Moves the hammers over, to strike two of each key\'s three strings.' }),
    slider('hammers', 'Hammers', ['soft, mellow', 'hard, bright'], 0.5,
      { on: 'setPiano', about: 'The hammers\' felt: pricked soft, a quarter as stiff, to lacquered hard, four times as stiff.' }),
    slider('unisons', 'Unisons', ['in tune', 'honky-tonk'], 0.25,
      { on: 'setPiano', about: 'How alike a key\'s two or three strings are tuned: exactly, to about 10 cents apart, a bar-room piano.' }),
    slider('age', 'Strings', ['new, ringing', 'old, dull'], 0.25,
      { on: 'setPiano', about: 'How old the strings are: old ones lose their sound up to eight times as fast.' }),
    slider('stretch', 'Wire', ['limp, pure', 'stiff, bell-like'], 0.5,
      { on: 'setPiano', about: 'How stiffly the strings bend, a quarter to four times real piano wire: stiff ones\' overtones lie further above their pitches.' }),
    slider('dampers', 'Dampers', ['worn', 'firm'], 0.5,
      { on: 'setPiano', about: 'How hard the dampers hold the strings: worn ones let a note ring on after its key.' }),
    slider('size', 'Soundboard', ['small', 'concert'], 0.5,
      { on: 'setPiano', about: 'The soundboard\'s size: 1.0 by 1.1 m to 1.6 by 1.8 m. A large one carries the lowest notes.' }),
    slider('board', 'Board', ['thin, loud', 'thick, sustained'], 0.5,
      { on: 'setPiano', about: 'The soundboard\'s thickness, 7.5 to 15 mm: a thin one takes the strings\' sound faster, louder and shorter.' }),
    slider('height', 'Mics', ['close', 'far'], 0.5,
      { on: 'setPiano', about: 'How far over the strings the two microphones are: 12 cm to 1.9 m.' }),
  ],
};
