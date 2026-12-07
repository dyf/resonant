/**
 * Gestures: what a performer does to an instrument, as against its controls (how it is built and tuned). An
 * instrument lists the gestures it takes (spec.gestures); keys, the pointer, MIDI and a sequencer all turn into
 * gesture events, which a voice takes through one method, voice.gesture(e).
 *
 * Every event: { gesture, at } plus the gesture's own fields; at is the audio time it happens (null: as soon as
 * possible). The page places every event at its time plus the one output delay every voice keeps (app/clock.js).
 *
 *   strike { u, vel }        a stick, mallet or beater lands at u (instrument units: centre 0, rim 1), vel 0..1
 *   press  { on, u, rub }    a finger rests on the surface at u (rub 0..1: how fast it moves), or lifts (on false)
 *   pedal  { value, fast }   a pedal moves to value 0 (up) .. 1 (down); fast: it was stamped (follow it quickly)
 *   foot   { down }          the foot stamps the pedal down, or lets it come back up (the hi-hat's chick)
 *
 * Strings will add: pluck { string, pos, vel }, fret { string, fret }, bend { amount }, mute { on }, release.
 */
export const DRUM_GESTURES = ['strike', 'press'];
export const PEDAL_GESTURES = ['pedal', 'foot'];

/** The hi-hat's rod follows its pedal critically damped, at these rates (rad/s): calm, followed (MIDI), stamped, let go. */
export const PEDAL_RATES = { calm: 2 * Math.PI * 12, follow: 2 * Math.PI * 40, stamp: 2 * Math.PI * 200, release: 2 * Math.PI * 25 };
