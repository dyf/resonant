/**
 * Gestures: what a performer does to an instrument, as against its controls (how it is built and tuned). An
 * instrument lists the gestures it takes (spec.gestures); keys, the pointer, MIDI and a sequencer all turn into
 * gesture events, which a voice takes through one method, voice.gesture(e).
 *
 * Every event: { gesture, at } plus the gesture's own fields; at is the audio time it happens (null: as soon as
 * possible). The page places every event at its time plus the one output delay every voice keeps (app/clock.js).
 *
 *   strike { u, vel, buzz }  a stick, mallet or beater lands at u (instrument units: centre 0, rim 1), vel 0..1
 *                            (a score may give where instead of u: near there, scattered as a player's strokes are)
 *                            buzz (the snare's): the stick is pressed into the head and left to bounce
 *   press  { on, u, rub }    a finger rests on the surface at u (rub 0..1: how fast it moves), or lifts (on false)
 *   pedal  { value, fast }   a pedal moves to value 0 (up) .. 1 (down); fast: it was stamped (follow it quickly)
 *          { value, which } on a piano, which: sustain (as without it), sostenuto or soft; the sustain pedal may be half down
 *   foot   { down }          the foot stamps the pedal down, or lets it come back up (the hi-hat's chick)
 *
 *   note   { on, pitch, vel, s, fret, slide, from }   a string plucked: the pitch (a MIDI note) finds its string, or s and
 *                            fret name it; on false lets the pitch go
 *                            from: a pitch still held, whose string it is hammered (or, slide, slid) to on
 *   chord  { on, frets, vel, up, mute }   strummed: a fret for each string from the lowest (null: not played), up: an
 *                            upstroke, mute: a scratch, the strings held still under the fretting hand
 *   bend   { semis, vib }    the strings being played bent by semis semitones, with vibrato vib semitones deep
 *
 * A score's gestures are checked against these fields (runtime/src/score.cpp): add a field there too.
 */
export const DRUM_GESTURES = ['strike', 'press'];
export const PEDAL_GESTURES = ['pedal', 'foot'];

/** The hi-hat's rod follows its pedal critically damped, at these rates (rad/s): calm, followed (MIDI), stamped (as the recorded foot came down), let go. */
export const PEDAL_RATES = { calm: 2 * Math.PI * 12, follow: 2 * Math.PI * 40, stamp: 2 * Math.PI * 37.4, release: 2 * Math.PI * 25 };
