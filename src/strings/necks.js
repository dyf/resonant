/**
 * What the page and the kernels need to know of each string instrument: its open strings' length (m), its frets, how many
 * frets past the one it is stopped at a string can meet, its strings' names, and where its pickups are (m from the bridge).
 * The rest of its physics, and these too, are the engine's (runtime/src/strings.cpp bassDefaults, guitarDefaults):
 * test/runtime/instruments.test.js holds the two together.
 */
export const BASS_NECK = { scale: 0.864, frets: 20, reach: 20, strings: ['E', 'A', 'D', 'G'], pickups: { neck: 0.192, bridge: 0.036 } };
export const GUITAR_NECK = { scale: 0.648, frets: 22, reach: 6, strings: ['E', 'A', 'D', 'G', 'B', 'e'], pickups: { neck: 0.165, bridge: 0.034 } };
