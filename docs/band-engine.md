# Toward a rock band engine

The drum kit grew instrument by instrument. A band (drums, bass, guitar) needs a few things the kit never did:
strings, continuous gestures, notes that end, voices that line up in time, and more compute than one engine
gives. This plan reshapes the engine for that, in stages. After each stage the kit sounds the same and every
test passes; the kit is the check that nothing broke.

## Stage 1: one clock, voices placed per instrument

- **One output delay for every voice.** Every gesture (key, click, MIDI note, sequenced note) is placed on the
  audio clock at its time plus one delay that every voice keeps, so a CPU voice and a GPU voice hit together.
  The delay is the GPU's look-ahead when a voice runs there, else the CPU threads' (`app/clock.js`).
- **Placement.** The engine switch becomes Auto / GPU / CPU. Auto puts each instrument where it runs best
  (`spec.prefer`): the plates (cymbals, hi-hat) on the GPU, where they get big grids; the heads (snare, kick,
  toms, drum) on CPU threads, which play them at several times real time. With the whole kit ringing, the two
  engines then share the work instead of one carrying it.

## Stage 2: gestures

An instrument declares its gestures the way it declares its controls: what a performer does to it (strike,
press, pedal; for strings pluck, fret, bend, mute, release). Keys, the pointer, MIDI and a sequencer all produce
timed gesture events (`{gesture, at, ...}`), which voices take as one message. A piece maps MIDI to its gestures
(the drums' General MIDI notes; a bass's notes to a string and fret).

## Stage 3: ramps within a batch

A batch is 10–40 ms. Parameters that a gesture moves continuously (a bend, vibrato, a slide's string length, a
pedal) are given at the batch's start and end and change step by step through it, on both engines, so they don't
step audibly.

## Stage 4: parts and couplings

An instrument is parts joined by couplings, each written once and compiled to both engines:

- **grid** parts, 2-D (heads, plates: today's update language) and 1-D (strings);
- **modal** parts (a body, a head given by its modes, the air in a shell) with one generic modal kernel;
- **lumped** parts (a beater, a bridge, a port: a few scalars);
- **couplings**: at a point (a bridge, a pickup), one-sided contact (a fret, a beater, the snare wires), through a
  shared matrix (heads and air), and global (the cymbal's stretching).

The kit kernel builds itself from the parts' own functions rather than by rewriting generated text. The kick and
toms move onto the generic modal parts, which ends their hand-written second copy.

## Then: the bass

Strings (1-D grids, stiff, with tension modulation), frets and fingers (contact), a bridge into a body (modal),
a magnetic pickup, an amp (signal processing in the audio thread, after the pickup).
