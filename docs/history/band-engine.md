# Toward a rock band engine

*A plan from the JavaScript engine's time, kept as a record: its stages and steps are done except where it says
so below. The engine is C++ now (`docs/architecture.md`); `docs/instruments.md` describes the instruments as they are.*

The drum kit grew instrument by instrument. A band (drums, bass, guitar) needs a few things the kit never did:
strings, continuous gestures, notes that end, voices that line up in time, and more compute than one engine
gives. This plan reshapes the engine for that, in stages. After each stage the kit sounds the same and every
test passes; the kit is the check that nothing broke.

*Since then the assemblies' GPU kernels are gone: one CPU thread plays the kick, toms and strings several times faster than a
GPU did (`docs/instruments.md`, "Only the grids on the GPU"). What this says of them on the GPU is the record.*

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

**Where it stands.** Modal assemblies are done (src/parts): an assembly is named modal parts (ranges of one list
of modes) plus components, each written once in a small neutral language for the phases of a step (sums over
the modes, scalar solves, implicit forces), with per-target code only where the targets differ in shape (the
shell air's sparse matrix, spread over a workgroup on the GPU). The kick and toms are the `drum2` assembly:
volume velocity, room, shell air, beater contact (Newton), close and far mics, tension modulation (SAV). Its C
replaced the hand-written `kk_run` (matching it to rounding: a 1e-7 nudge to the stroke moves the output as
much); its WGSL replaced the hand-written kernel, in the kit kernel too. Events (a stroke, a release, a new
landing) now happen at their sample on both engines. The generated C is about 6% slower than the hand-written
one on the CPU; the GPU's is unchanged in shape.

Still to do then: point couplings between parts (a bridge), constraints (a fret), 1-D grid parts or modal
strings, and the kit kernel built without text rewriting. Since done: modal strings (step 7), the frets as a
one-sided constraint (step 8's fret buzz) and the kit kernel rewritten as tokens, not text (below). Still open:
point couplings between parts, which an acoustic body would need first.

## Step 7: the bass

Done (`docs/instruments.md`, "The bass"): four strings as one modal assembly with tension modulation, hands (plucks, fretting
as retuning at the sample with the motion kept, damping), two pickups and an amp, on both engines; notes from
the pointer, keys and MIDI. What it added to the assembly machinery: an event queue (up to 8 events a batch, in
sample order, several of a kind), per-part events, `next` arrays the host fills, an implicit per-mode `post`
hook, per-assembly mode caps, and the K1/K2 form of the modal step (float32 pitch).

Not yet then: bends and vibrato, slides, fret buzz and slap (all came with the guitar, step 8, below), the neck's and body's own modes at the bridge (dead
spots), and choosing between the two pickups' tones by hand.

## Step 8: the guitar

Done: the bass's code became a family (`src/strings`): an instrument is its strings' list, scale, losses and
pickups; one assembly factory builds its kernel and C. The guitar adds chords and strums, palm muting, MIDI on
its own channel, a pickup weighting by string mass, and a two-stage, oversampled amp with a cabinet.

Then the techniques, for both: bends and vibrato (extra tension through the tension-modulation term, gliding;
an in-kernel oscillator), slides (a fret at a time), hammer-ons and pull-offs (legato), fret buzz (two frets
under each string as an implicit one-sided contact; the action as a control) and slap and pop. New in the
assembly: components that join an event another component owns (the frets' gaps and compliances with `tune`).

Not yet: feedback (the amp's sound driving the strings back), the body's and neck's own modes, string-to-
string sympathetic coupling through the bridge, squeaks from a sliding finger. An acoustic guitar would be the body's turn: a plate and the
air in it, coupled to the strings at the bridge (a point coupling between parts, the first the assemblies need).

## Engine work after the guitar (the audit's order)

Done: a master limiter; guard rails (a heap arena per engine, per-part tension modulation, bends clamped, modes
above fs/4 inert); the strings' hot path (the fret contact skipped when no string can reach a fret); everything
per sample after the simulations in C (`src/dsp`: pickups, amps, rate conversion, the master bus), the GPU
voices' share of it in the audio thread; one GPU voice core for the drums and strings with voice registries;
golden spectra and voice logic tests; a thread pool and an Auto that keeps to the CPU's budget; and the code
generation through a parser: the neutral language is parsed, checked (names, types, argument counts, with the
assembly, phase and line of a mistake) and written as C or WGSL (`src/lang/neutral.js`), and the kit kernel is
built by rewriting each instrument's kernel as tokens and declarations (`src/engine/wgsl-tokens.js`), not
patterns in its text. Both reproduce what they replaced: the golden spectra to rounding, the kit kernel token
for token. What is still text: target code an assembly brings for one target only (kept aside, its @references
and arrays filled in by substitution).
