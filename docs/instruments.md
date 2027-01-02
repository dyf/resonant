# How the instruments work

The physics of each instrument, how the engine plays them together, and where they still fall short. For
scores, the command and Python see [headless.md](headless.md); for building and testing,
[development.md](development.md).

## Adding a grid instrument

[architecture.md](architecture.md) says when to put an instrument on a grid, where its parts go, and where the other kind goes.

Its controls (`src/instruments/<name>.js`, with `controls.js`) are a list of sliders, choices and held buttons,
each naming the setting it sets, its default, its labels, and what a change does (new parameters, a rebuild, the next
hit, or a method of the voice). The page draws them for the instrument on show and keeps each instrument's values,
with no page code of its own. What they set in the step is the spec's `control`: two functions of the settings, the steps a
sample and the parameters.

The tests that go through every grid instrument (its controls, grids, parameters and rates) take a new one from `specs()` by
themselves. Add a scenario to `test/reference/make_golden.py`, with the matching equations in `reference.py`, for a check
against an independent simulation, and one to `test/runtime/gpu.test.js`, which holds the CPU's step and the GPU's together.

## Simulation rate and steps per sample

The page simulates at a chosen rate (32, 40, 44.1 or 48 kHz) and resamples to
the sound card's rate (`runtime/src/dsp.cpp`: 32-tap Kaiser polyphase, in WebAssembly, better
than −78 dB in band). Every instrument parameter is defined per 48 kHz sample
and scaled by the steps per 48 kHz sample (`r` in the specs' `params`), so
pitch, decay, hit strength, the finger and the crash do not depend on the rate
or the step count. Each instrument picks the fewest steps per sample that keep
its explicit scheme stable (`steps(ui, fs, R)`); for the cymbal that depends on
thickness, so it changes while you play, and both engines retime their state
(keep the velocity) when it does. On the GPU that is a small pass queued between
two batches, so nothing waits and there is no gap.

The stable step length of a stiff plate is fixed in seconds, so a lower rate
does not make the cymbal cheaper: it needs about 140,000 steps a second at the
default thickness whatever the rate, and whole steps per sample only round that
up. The drum takes
one step per sample, so for it a lower rate is proportionally cheaper.

The cymbals' and hi-hat's coarser grids, those they are played on live, do better: one step a sample, with the bending
corrected for it ("One long step", under The crash and the ride). There a lower rate is cheaper too, until a cymbal takes two.

## The snare

The kick's two-head model (below) at a 14" snare's size (`instruments/snare.js`): a struck head, a bottom head of thin
film (0.06 mm), the air between them, and 20 steel wires lying across the bottom one. Its values were fitted to one recorded snare
(Virtuosity Drums), struck hard and softly with its wires on and thrown off: one drum for all four strokes.

- **Wires** (`runtime/src/drum_wires_step.cpp`, `wireModel` in `runtime/src/drum_wires.cpp`). Each is a string of its own, 28 cm long with 28
  points along it, tuned to about 32 Hz and unlike its neighbours, its ends held 0.025 mm past the head by the strainer, so that it
  presses on the head. A point can push the head but never pull it. The head throws the wires off and they slap back, all along their
  length and never quite together: the buzz, louder and longer the harder the stroke. Nothing adds noise: it is all contact.
- **The bottom head** is what the wires play, so its shapes run to 17 kHz (the toms' stop at 4). Offline it has them all; live the
  page takes it as far as there is room, 4 to 14 kHz, 6 to begin with (the detail slider, and Auto's steps). Below 17 kHz the buzz loses
  its top: at 8 kHz it is a little darker, at 4 clearly so.
- **The contact** is solved at each step's end for all 560 points together, since a push at one moves the head under the rest: five
  passes, in a quarter of the points at a time by symmetry, on six combinations of the wires' rows that say all 20 of them.
- **Buzzed strokes** (`5z` in the notation) press the stick into the head and leave it to bounce, which a closed roll is made of.
  The fingers hold it to the head as a spring does, so that its bounces come as often when they are low as when they are high, and lift
  it once it lies still. How stiffly they hold it and how they give come from the same drum's recorded buzzes (`physics`' `buzz`). One stick goes on bouncing as the other strikes, so a roll has no gaps;
  a third stroke takes over the older of the two.
- **Snares off** lifts the wires away: a high, ringing tom, for about a tenth of the work.
- **The mic** hangs over the kit, 0.8 m above the head and off to one side, and hears the bottom head's sound (the wires' buzz) off the
  floor, 3.8 ms later (`floorMic`). Close, 6 cm over the head, or a metre in front are the other two.
- **On the CPU only.** The wires' tables, three quarters of a megabyte read every sample, are more than a GPU's workgroup holds, so the snare stays on a
  CPU thread wherever the rest of the kit runs. Offline at full detail it takes about as long as it sounds, on one thread.

## The kick drum

A kick about 20 inches across and 15 deep: two Mylar heads, the air in the shell, a pillow, an optional port in
the front head, the room, and a beater on a pedal (`runtime/src/drum_model.cpp`, `instruments/kick.js`). Its values were fitted to a
recorded kick, struck hard twice and heard from inside and out: Naked Drums by Wilkinson Audio
(https://github.com/sfzinstruments), licensed CC-BY 4.0. One drum's values serve both strokes and both mics; the size is
what the fit settled on, not a measurement. The recordings themselves are not in this repository.

- **Heads** are the exact modes of a circular membrane fixed at the rim (Bessel
  functions), up to 14 kHz on the batter and 2.5 kHz on the front head, with uneven lugs mixing the low ones (as the
  toms' do, below). Modes the beater barely reaches are left out (at most 1,200 in all).
- **The air on the heads**: a shape finer than the sound's wavelength holds the air near it, so each head mode is
  heavier by the air on its two sides (`airMass` in `runtime/src/drum_head.cpp`), and lower.
- **Air in the shell** is the cylinder's pressure modes up to 1.5 kHz, including
  the uniform one (the air spring between the heads), coupled to both heads
  through closed-form overlap integrals in a symmetric form.
- **Port**: the air plug in the hole is a piston with the plug's inertance and loss.
- **The pillow** (Muffling) lies against both heads and in the air. It is soft, a dashpot behind a spring: it drags on
  motion slower than its own rate (180 Hz) and only gives with what is faster, so the highs ring on. In the air its loss
  grows as the frequency's square.
- **The foot** stays on the pedal: it catches the beater about a centimetre off the head as it comes back, and leans it on the
  head again. So the beater's 0.23 kg rides on the head, and its weight sets the thump (it starts near 55 Hz and
  settles at 35) as much as the tension does: over its whole range the tuning moves where it settles only from 34 to 40 Hz.
- **Beater**: a nonlinear felt or plastic contact (Hunt–Crossley), solved implicitly each step. A new stroke starts from
  the head's surface wherever its ringing has it. It lands in the same place every time, as a beater on its pedal does.
  The finger buries the beater: the foot pushes it into the head and the leg soaks up the motion.
- **Room**: passive networks on each head's volume velocity give radiation
  loading and damping: the compressing modes radiate well and die fast; the boom radiates as a dipole, weakly, and lasts.
- **The mic inside**, 17 cm off the batter, hears the pressure in the shell from the air's own modes, and above 1.5 kHz the
  batter itself (Rayleigh's integral, with the time sound takes from each point of the head). It is a real mic, not a
  perfect one: its diaphragm stands on a spring and the air leaks round behind it, so it loses the lowest tones, two
  first-order high-passes at 42 Hz (`runtime/src/drum_step.cpp`, `micCut`). That is a fitted property of the microphone, not of
  the drum: the drum itself pushes more air at 10 to 30 Hz than the recording holds.
- **The mic in front** is the far field of both heads 1 m away, the batter delayed by the shell and, as it faces the other way,
  heard only as far as its sound bends round the rim: less by 1/ka.
- **Pitch glide**: each head's tension rises with its stretch
  (Kirchhoff–Carrier), entered by a scalar auxiliary variable so the energy can
  only fall; the plastic's friction resists the stretch, as in the toms.
- **Scheme**: one explicit step per sample; each head mode has its exact
  frequency and decay; the air modes take the plain central-difference stiffness,
  which keeps the coupled quadratic form non-negative (the exact-frequency
  version made a port or a slack head grow).
- **Checked against** a NumPy prototype of the simpler drum (even lugs, no pillow or foot: the same coupled frequencies to 0.15 Hz) and,
  as it is now, the recordings: `docs/headless.md`, "Against real instruments".

## The toms

The kick's two-head model at tom sizes (`instruments/tom.js`): 10, 12, 14 and 16 inch shells, tuned by the size's
range, with a drumstick for the beater, and with the same uneven lugs, losses and mics as the kick (`whole` in `runtime/src/drum_model.cpp`). The
values were fitted to a recorded high tom and low tom (Virtuosity Drums), taken as 12 and 14 inches, each struck hard and
softly with one drum's values for both strokes; the 10 inch takes the high tom's heads, the 16 inch the low one's.

- **Uneven lugs.** Six lugs are never equally tight. The tension in the head's plane obeys Laplace's equation, so their
  unevenness reaches inwards as (r/a)^q cos qθ, q = 1, 2, 3. It mixes the round head's shapes and splits each sideways
  pair in two, a few hertz apart. The mixing is one eigenproblem in units of the mean tension (92 shapes, those with
  j < 20): the tuning does not enter it, so it is solved once. The finer shapes mix too, but leaving that out changes a
  stroke by 0.2 to 0.6 dB and no pitch. These low shapes stay where the lugs put them, so where round the drum the stick lands
  matters a little; the finer ones turn with the stroke. The bottom head and the air have both turns of each shape.
- **What takes the sound away**: the plastic's own loss, which rises with frequency and levels off towards 2 kHz; each
  shape's radiation from its open side (Rayleigh's integral in the far field; the room's networks take the m = 0 shapes'
  part); and the shell giving on its mount, bouncing (m = 0) and rocking two ways (m = 1).
- **Friction as the head stretches** (Kelvin and Voigt): the tension a stroke adds is that of stretch + s d(stretch)/dt, with
  s of 0.19 ms in the high tom and 2 ms in the low one. It is solved with the step (`tensionModulation`), so it can only take energy out.
- **Where the stick lands** (the kick's beater too): the page works out, for each stroke, how hard that spot
  pushes each batter mode (the mode's mean over the stick's tip, `strikeWeights` in `runtime/src/drum_model.cpp`), and the
  engine takes them at that stroke's sample. A centre stroke sets mostly the rings going (the m = 0 modes), one off the
  centre the nodal-diameter modes too. The model keeps every mode a stroke anywhere could reach.
- **The mics over the head** (over the kit, the default, where the recordings' was; or close): Rayleigh's integral over the
  batter with the time sound takes from each point to the mic. A mode rings at one frequency, so a delay turns its
  phase: the pressure is a weighted sum of the modes' accelerations and velocities. The mic 1 m in front hears only the
  heads' pumping (the m = 0 modes), so it can't tell where a stroke landed; those over the head hear every mode. For a
  stroke at angle phi each finer mode's weight is that at angle 0 times cos(m (psi - phi)). When the weights change, the
  mic's last readings are read again through the new ones, or its acceleration would jump.

## The crash and the ride

Two hammered bronze plates (`runtime/src/cymbal_spec.cpp`), each with values fitted to recorded strokes (`CRASH` and `RIDE` there), on
one update. The Kind control picks which.

- **The plate** is stiff at the bell and softer from its edge out to the rim, unevenly: a fixed draw of thick and thin
  spots (`hammered.cpp`) stands for the hammering, so every grid plays the same cymbal. Its middle rests on
  a soft felt, which holds it up and rubs it; its rim is free (a ring of cells outside the plate), with
  bronze's Poisson ratio in the bending. Once the stick has left, only the stand
  pushes the plate as a whole: the felt under its middle, and a spring that brings it back level at 3 Hz, below hearing. (Freer, it
  swung so far that single floats rounded its highs into a hiss, loud with the Wash at 0.)
- **It is dished** (`shell.cpp`, `plate_step.hpp`). A cap of height H and radius a has to stretch to bend, except in the shapes
  r^n cos nθ, which it bends in freely. So all its other motion is held by a spring, at c · 2H/a² radians a second (c:
  sound in bronze, 3600 m/s). The free shapes up to n = 10 are found once a sample and carried on in a straight line
  between.
- **One long step** (`Corrected` in `plate_step.hpp`). On a coarse grid a wave a few cells long bends too little for its length, and
  one too quick for the step makes the scheme blow up, so the stiff bell would set the step for the whole plate. Both are
  put right at once. The displacement goes through a small stencil before the bending, and what comes out through the same
  stencil after it, so the bending stays symmetric and nothing is won or lost. Each cell's two weights go by how far a wave gets there
  in a step (`test/reference/bending_weights.py`): they put its tones nearest the true plate's and hold the shortest waves to what the
  step can follow. So one step a 48 kHz sample does for what took two or three, and though each is more work the crash on 48² went from 1.9 to 3.4 times real time on a thread. The stick takes
  shorter steps than the plate (`stickSteps`): four to each of the plate's at one a sample, two at two. The ride's tip is off the plate again in
  a tenth of a millisecond, and followed in fewer it left with more than it brought: at 32 kHz the ride rang 20 dB too loud. And the smooth part of the curve is found every fourth sample. When the weights change while it rings (another
  rate, a turn of Thickness), the plate is moved to where its bend is the same, or it would hiss. The fitted grids (64², the
  hi-hat's 128²) keep the plain bending and its shorter steps. On the GPU (`plate.wgsl`) a cell takes three turns for it, as its
  neighbours have their part in each; a hi-hat finer than 72² has no room for that in a workgroup's memory, and steps plainly. For
  10.7 ms of sound an RTX 5070 Ti went from 7.6 to 5.1 ms on the hi-hat, and from 5.5 to 2.6 on the crash on 48².
- **What it loses:** a little at every frequency, to the metal and the air more as the frequency rises, and to heat
  flowing between the face that is squeezed and the one that is stretched, which levels off once a bend is too quick
  for the heat to cross.
- **The stick** (`plate_step.hpp`) is a hickory 5A: a tip that lands at a speed and presses the plate through a spring
  that stiffens as it squashes, on a stick with eleven bending shapes of its own, which ring on after it and are heard,
  each length of the stick after its own travel time to the microphone.
  The contact is solved with the plate every step, so a harder stroke is shorter as well as louder, and the plate can
  throw the stick off or meet it again.
- **The microphone** stands in the air over the plate (`runtime/src/ears.cpp`). Waves shorter than the plate come to it
  from each cell after the sound's travel time, and once more, upside down, from the plate's other face round the rim.
  For longer ones, whose two faces all but cancel, it hears the exact sound of a moving disc in free air, found from 16
  smooth shapes. The two meet at wavenumber times radius = 5, by a fourth-order Linkwitz-Riley filter. No tone is cut:
  the lowest hardly sound because a bare plate hardly sounds them. The paths are within about 1 dB for a microphone
  30° or more above the plate, and too loud nearer its plane.

The steps move each cell by how far it moves, not as twice its place less its last one: in single floats that
rounded enough for a plate free to tilt to tip slowly over, and a fit made with it was fitted to the rounding.
`test/reference/reference.py` is the same physics written again in NumPy in double floats; the engine matches it.

The Wash control sets the stretching: an energy added to the plate,
time-stepped so that it can never make the plate unstable
(`plate_step.hpp`):

- **Local stretching.** Each cell stores membrane strain energy from its own
  slope: V = γ/2 · Σ q², q = |∇w|²/2 with central differences. Only the metal stretches, not the ring of cells outside a cymbal's
  free rim, or the rim would hang on springs to thin air. Because V is a
  sum of squares, a scalar auxiliary variable (SAV) step keeps a modified energy
  that can only fall, however hard the plate is hit. Central differences see the
  grid-scale ripples as flat, which keeps the SAV variable in step with the
  motion; the variable is also restarted when the strength changes, kept
  non-negative, and pulled down if it drifts high (each guard only removes energy).
- **Cost.** One workgroup-wide sum per step on the GPU, everything else from
  workgroup memory.

## The hi-hat

Two 14 inch cymbals facing each other, drawn side by side in one grid (top left, bottom right; `runtime/src/hihat_spec.cpp`).
Each is the crash's plate (above): dished, hammered bronze, its rim free, its splash the metal stretching. Its values were
fitted to recorded strokes, one hat for open, half-open, closed and the foot: Naked Drums by Wilkinson Audio
(https://github.com/sfzinstruments), licensed CC-BY 4.0. The recordings themselves are not in this repository. Nothing
is filtered and no tone is set: where the cymbals sit is all that differs between open and closed. What the pair adds:

- **They meet** (`hihat_step.cpp`). The top cymbal's cell (i, j) faces the bottom one's at (i + G/2, j).
  After each step's update, a facing pair whose cells would overlap is pushed apart by a Hertz-like force (overlap^1.5, and
  a little viscous part), solved implicitly per pair: Newton on the overlap, which comes down onto the root without
  overshooting (the equation is convex), a fixed 4 steps on every backend. Where they touch they also rub, and
  pressed together the pair soon loses what it has (`shut`): that chokes the closed hat and ends the foot's chick. The rims are a
  few tenths of a millimetre uneven (`wavy`), so they meet in scattered places: half-open they chatter there, which
  is the sizzle.
- **The air between them** (`hihat_step.cpp`) is a layer millimetres thin and as wide as the cymbals. Each cell has a pressure
  and the air's speed through its four faces; the walls drag on it (12 viscosity / gap² of a slow flow, and of a sound
  what the thin layers at the walls take: more the higher it is, or the highs ring on in there however well the cymbals are held),
  and at the rim it leaves through a slit, losing the speed it had. Between a narrow cell and a wide one it has their mean gap,
  but no wider than its step can follow for the narrow one (`widest`): pressed rims beside a dished cymbal's wider gap fed themselves
  sound without end on the live grid. It pushes the cymbals apart as they shut, damps whatever pumps it, and is heard
  as it is blown out.
- **The pedal.** The top cymbal sits on the clutch's felts, a stiff spring that gives a little late, and the clutch on the
  rod. The rod is an actuator in the parameter block (critically damped towards the pedal's target, evaluated per step in
  every kernel). The top cymbal is simulated in the rod's frame: it feels the rod's acceleration as a body force, and the
  rod's place enters the gap.
- **The stick and the microphone** are the cymbals'. The microphone hears the two together: what they do
  alike as one bare disc, half of how they differ as a disc in an endless wall (the air between them has nowhere to go but
  out), and what is blown out at the rim.
- **On the GPU** both are in one workgroup (`runtime/gpu/hihat.wgsl`), each thread working pairs of facing cells. (With a
  workgroup for each cymbal they swapped their cells through the GPU's memory every step, about a third of the time.) A
  workgroup's memory holds up to 96². On an RTX 5070 Ti the live 72² takes 8.9 ms for each 10.7 ms of sound (the whole
  kit together 9.4), 80² 12 ms.
- **On a CPU** 72², 36 cells a cymbal, is the least, as the crash's, at one long step a sample as a cymbal takes; the air
  between them takes two or more to each. On a Ryzen 9 9900X one native thread plays it at 2.1 times real time (80² 1.8, 88² 1.5) and four
  at 3.8; a thread of the page's WebAssembly at 1.15, and 1.36 at 40 kHz. Offline renders take 128². The air is a quarter of a step, the
  bending a fifth: a cell's three quotients come out of one division, and only the cells at the rim do the rim's arithmetic.
- **Pressed, it hisses:** single floats round each cell's place, the coarser the further it is from 0, so a pair held bent
  1.5 mm against each other never quite stops: 53 dB under a stroke on 128², 63 on 72². So with the rod below where they
  touch, that much counts as silence (`silenceAt` in `runtime/include/resonant/sim.hpp`), and the voice goes to sleep.
- **Controls:** Pedal (0 the foot up, 6 mm apart; 0.6, the default, a hair, open as it is mostly played;
  0.62 half-open; closed from about 0.7; 1 pressed 1.5 mm together), the Foot (button or hold F) for a fast close, the
  chick. Thickness, Wash, Damping and Mallet as for the cymbal.
- **Units:** displacement 0.14 per mm.

## The bass

A 34-inch-scale electric bass (`runtime/src/strings.cpp`, `instruments/strings.js`): four roundwound strings, E A D G, as modes.
Each string is pinned at the bridge and at the fret that stops it: a stiff string, in two polarizations (vertical,
towards the frets and the pickups; horizontal, a hair higher, so the two beat slowly), with Kirchhoff–Carrier tension
modulation (a hard pluck starts a few cents sharp and settles). About 750 modes in all, up to 9 kHz.

Its values are fitted: an optimizer set the physical parameters so the simulated notes match recordings of a real bass
straight from its pickups (Karoryfer's Black and Blue Basses, CC0): tensions, stiffness, losses, the neck, the pickups and
their coils, the action, and where and how hard each note was plucked. All the strings are fitted together
(twelve notes, from the real bass's low B to its G), each with its own tension, stiffness, core and height over the
pickups; the stiffness is held to what the recordings measure. Slap and pop, and the thumb, have no recordings to fit.

- **Losses** per mode: s0 + s1 f + sn n + s2 f² (n: the overtone's number; all but s0 grow with the strings' age, and
  the Strings control's default is the fitted strings). Up and down, the neck also takes energy at its own two resonances,
  as a real neck's dead spots do.
- **The frets:** a string swinging wide enough meets any of the 20 frets past its finger and rattles on them: a stiff
  one-sided spring, solved at the new step for the frets it meets together. Its height over them is the action plus
  the neck's slight bow. The sums are skipped while no string can be near a fret.
- **Hands:** a pluck pulls the string with a force that rises smoothly over a few milliseconds (a pick) to about
  twenty (a finger; the fit's 50 would sound late), spread over the fingertip's or pick's width, at an angle between the two
  polarizations; then the string slips off it, over 2.6 ms for a finger; while it holds the string it also damps it. Fretting stops the string at the
  fret: the string's tables (frequencies, losses, pickup weights) switch at that sample, its modes keeping
  their motion (a hammer-on). Lifting the finger damps the string (implicitly, so any rate is stable); the
  thumb style rests the palm on the strings.
- **Notes:** a note picks a string and fret near where the fretting hand already is (`bass.place`). Click a
  string at a fret (past the frets: the open string); keys Z X C V B N M , . / play E minor pentatonic over
  two octaves; MIDI notes on any channel but 10 (the drums').
- **Pickups and amp:** two magnetic pickups, blended. A pole's field weakens with distance, so the flux through each
  string depends on how high over the pole it is and how far beside it, and the coil's voltage is how fast that changes: a
  wide swing sounds brighter, and the strings' heights set their balance. Then the coils' resonance with the cable
  (the tone knob; its default is the fitted coil), a preamp
  that saturates smoothly, and a cabinet. The amp is C (`dsp/dsp.c`): in the voice's thread.
- **Engine:** `runtime/src/strings.cpp` and its step, `string_step.cpp`, on the CPU (about 24× real time in a thread). A string's tables for a fret are
  worked out in double precision when the change is asked for, and the string goes on with them from its sample.
- **Pitch in float32:** every mode advances as u' = 2u − u_prev − K1 u + K2 u_prev, K1 = 2 − 2R cos ωh and
  K2 = 1 − R² kept apart from the 2 and the 1: stored as A1 = 2 − K1 they lose the low modes' pitch to
  rounding (cents at 40 Hz). The C compiler is kept from folding it back (`pa_step`).

## The guitar

A 25.5-inch-scale electric guitar with two humbuckers (`instruments/strings.js`, the same `strings.cpp` as the
bass): six strings of a light set, three wound and three plain (the plain G is the stiffest), about 770 modes up
to 12 kHz. All six are fitted as the bass's are, to a real guitar's open strings straight from the pickups
(Karoryfer's Black and Green Guitars, CC0). Its strings can meet the six frets past the finger (more made no difference).

- **Chords:** the number row strums chords (at first 1–5 power chords E5 G5 A5 C5 D5, 6–0 open chords Em G C D Am), down
  from the low strings, or up with shift: string by string, 6 to 20 ms apart (closer the harder the strum), never
  quite evenly, each a little lighter than the one before. Strings outside the shape are damped by the fretting hand.
  Muted (S, `mute` in a score, `x` in the notation), a strum is a scratch, on the strings of the chord before: a click
  of about 50 ms. A click on the picture plays one string at a fret; MIDI notes on channel 2 (several at once land on
  different strings).
- **More chords on the keys** (`app/chords.js`): the guitar's "Chords on keys 1 to 0" control swaps the number row for funk's (Am7 A7
  D9 E9 A9, then Am F C G Em on the four thin strings, frets 7 to 12), and "Up the neck" moves either ten up to 10 frets
  higher, as behind a capo.
- **Overtones:** they fade by their number, at the same rate on every string (measured on two guitars), so the thin
  strings stay bright. Each fades fast, then lingers, as theirs do: the up-and-down swing, which the pickups hear best,
  loses its energy 2.75 times faster than the swing along the body, which they hear a little. The pick pushes mostly along the body: an ordinary note barely brushes the frets, one dug in growls on them.
- **The bridge** gives a little (1 µm a newton), so the strings ring each other: a note stopped leaves the open strings
  it shares overtones with sounding, 35 to 55 dB down. (How much is judged, not measured.)
- **Palm mute:** a damping on every played string while it rings, from open to chugging.
- **Amp:** the pickups' resonance; a high-passed, mid-pushed input (as a drive pedal tightens one); two gain
  stages, soft then harder and a little lopsided, at twice the sample rate so their harmonics don't fold back;
  bass, mid and treble; a 4×12 cabinet (the speakers' low resonance, their presence peak, a steep roll-off).
  Gain goes evenly from clean (0) through a light crunch (0.25, the default) to high gain, the level kept about even.
- **Techniques** (both instruments):
  - *Bends and vibrato:* extra tension on a string, through the same term tension modulation uses (every
    mode's ω² rises by ΔT k²/μ: a whole-step bend lands within a cent), gliding over ~40 ms; vibrato from one
    oscillator in the kernel (5.5 Hz). Drag across a held string (half a row: two semitones), hold ↑ (a whole
    step) or ↓ (vibrato), or the MIDI pitch and mod wheels.
  - *Slides:* the fretting finger moves a fret at a time (the pitch steps, as on frets), the string's motion
    kept. Drag along a held string, or play legato with Legato set to Slide.
  - *Hammer-ons and pull-offs:* a note while another rings on its string moves the finger without a pluck (a
    pull-off plucks a little as the finger leaves); letting the new note go goes back to the one still held.
  - *Fret buzz:* the next two frets towards the bridge sit under the string by the action (set at the 12th
    fret; the saddle twice that; a little neck relief). A one-sided penalty on the overlap, solved implicitly
    for both frets together, so it is stable however stiff: a hard pluck, a low action or a slap rattles.
  - *Slap and pop* (the bass's "Slap and pop" style): the thumb strikes the low strings down onto the frets
    over the end of the neck; a finger snaps the high strings up and lets them hit the frets.
- A strum is up to eighteen events (a damp, a fret and a pluck per string): a batch takes up to 16, and the
  engines split the rest at the sample they fall on.

## The piano

A 2 m grand: 88 keys, their hammers, 230 strings, two bridges, a soundboard, dampers and three pedals, heard by two microphones
over the strings (`runtime/src/piano.cpp`; the step, `piano_step.cpp`). It plays on the CPU only (below). Everything is fitted to one real
piano (a Yamaha C5: [fitting.md](fitting.md), and [headless.md](headless.md) for how close it is).

- **Hammers:** a weight of 10 g in the bass to 5 in the treble flies at its strings, and its felt pushes back as a power of how far it is
  squeezed, losing some on the way. So a harder stroke is brighter: the felt is stiffer the more it is squeezed, and lets go
  sooner. The push is solved within each step (Newton's method), so no stiffness blows up.
- **Strings:** one to three a key, 27 Hz to 4.2 kHz, stiff (their overtones lie above whole multiples: at the top by a semitone and more), each swinging
  up and down and sideways, and tuned a fraction of a cent apart. They pull on one bridge: together at first, so the note drops fast, then against
  each other, so what is left rings on. Their pull along their length rocks the bridge too.
- **Every string is always there.** All 88 keys' strings hang on the bridges, and ring along when their dampers are up. A
  key not being played has its strings counted as one; a stroke takes them apart. The lengths behind the bridge ring as well.
- **Soundboard:** a spruce plate 1.3 by 1.4 m, 10.5 mm thick, stiffened by its ribs, crowned, its edge held by the rim: about 1300 modes. Strings, bridges
  and board are one small set of equations a step, so a string gives its energy to the board at the rate the two together decide: there is no
  decay to set. The iron frame hands on some of the hammer's push, and the key knocks on its bed.
- **Microphones:** what each mode sends to each of the two, from every point of the board, less what comes round the rim from
  underneath. They are the mix's left and right; the piece's stem is the two together.
- **Dampers:** felt on the strings of keys 1 to 68, over a place and a length, so they take some overtones and leave others; the top 20
  keys have none, as on a real one. The right pedal lifts them all, as far as it is down; the middle one keeps up those
  of the keys down when it is pressed; the left one moves the hammers over, to miss one string of three.
- **How much it plays live:** in the page it takes one thread. On a Ryzen 9 9900X that thread runs one note at 4.5 times real time, 16
  notes a second with the pedal never lifted at 1.9, and all 88 keys at once at 1.5. A computer half as fast plays all but the last two.

**Why not on the GPU:** the step was compiled for it too, and gave the same sound (within -100 dB). But everything meets at the bridges every
sample, and a GPU's threads take 12 µs just to add up what they each have, before a string has moved. One processor thread
plays a whole note in 1.6 µs a sample, all 88 keys in 14. (An RTX 5070 Ti against a Ryzen 9 9900X, native: 0.2 times real time against 13 for one
note, 0.08 against 1.5 for all 88.)

On the page, a click plays the key under it (harder nearer its front), and dragging runs along the keys. With the piano on
show the computer's letters are its keys, and the space bar the right pedal.

Not modelled: the lid (it is off), the noise of the pedals and of keys coming back up, and the keys' own mechanics.

## Playing a kit

Every instrument that has been played stays alive as a **voice** (in the engine's session), whichever engine runs it:
a grid, or modes with a step of their own (the two-head drums, the strings, the piano). Every kind has a CPU voice (`runtime/src/voices.cpp`), whose simulating side (`runtime/src/sim.cpp`)
runs in a worker or the worklet; the grids have a GPU voice too (`gpu_voices.cpp`). The others are a few hundred modes that
meet several times a sample, which one CPU thread plays far faster than a GPU ("Only the grids on the GPU", below).
The kit's pieces are listed in `src/core/kit.js`: each is an instrument with a preset (the crash and ride are both
the cymbal, a 17" one 0.7 mm thick and a 21" one of 1.6 mm), a mic, a level and pan, a key and its General MIDI
notes; the picker, the key hint and the MIDI map all come from it. The page's view is the whole kit
(`app/kit-view.js`: each piece's own picture, laid out as the drummer sees it, with where it runs; a click plays
the piece under it and selects it) or one piece large (a click on its name, or `#view=piece` in the address). The
selected piece's controls and readouts are in the panel; the others keep sounding and keep their own settings. The audio
thread (`cpu/worklet.js`) mixes all voices, each at its level and pan as the drummer hears them, and the mix
goes through the room the band plays in, if there is one (below), a DC blocker, its gain and a look-ahead limiter, with no
reverb or other effect. Everything per sample after the simulations runs in WebAssembly: the CPU voices do their own pickup,
amp and rate conversion in their thread; the GPU voices send the page their raw samples and the audio thread
does their pickup and rate conversion, so the page does no per-sample work.

- **Keys:** J kick, K snare, L hi-hat, ; crash, ' ride, U I O the toms, F the hi-hat foot; with shift,
  softer. They play their piece wherever it is (building it the first time), whatever control has focus.
- **Songs** (`app/player.js`): the page plays a score live on the kit, those of `app/songs.js` (from `examples/`) or one you open (its
  format: [notation.md](notation.md), or JSON: [headless.md](headless.md)), and you can play along. The engine reads it as the native renderers do,
  mistakes included; each event goes to its voice about a tenth of a second early, with its time. What the song sets
  (the hi-hat's pedal, say) goes back when it is over.
- **Gestures** (`instruments/gestures.js`): what a performer does to an instrument, as against its controls:
  strike, press (the finger), for the hi-hat pedal and foot, for the bass and guitar note and chord, and for the piano
  note and pedal.
  An instrument lists the gestures it takes. Keys, the pointer, MIDI and the controls that are really gestures
  (the pedal slider, the foot button) all become timed gesture events for a piece, and a voice takes them through
  one method. The pieces' MIDI notes and controllers map to gestures (`kit.js`: the hi-hat's pedal note is the
  foot down and up, controller 4 its pedal).
- **Ramps** (`runtime/src/params.cpp`): a grid instrument names the parameters that should glide (`ramps` in its spec: the drums'
  wave speed, the cymbals' stiffness). When a control moves while the instrument rings, they go from where they
  were to their new values over 30 ms, step by step: each batch's block carries a start value and a change per
  step, which the update adds up at its step. The ramp is laid out in samples, not batches, so the GPU and the
  CPU, batching differently, follow the same line (every batch starts on it). Strings will bend and slide this way.
- **One clock** (`app/clock.js`): every gesture (a key, a click, a MIDI note) is placed on the audio clock at its
  time plus one output delay that every voice keeps, whichever engine runs it, so a voice on the CPU and one on
  the GPU sound together. The delay is the GPU's look-ahead (40 ms, more after a dropout) while any voice runs
  there, else 15 ms (the CPU threads keep about 11 ms ahead). A new CPU thread holds timed strokes until its player
  first says where playback is.
- **Placement:** the engine switch is Auto, GPU or CPU. Auto (the default; `#engine=gpu` or `cpu` in the
  address picks another) puts each instrument where it runs best (`prefer` in its spec): the cymbals and hi-hat
  on the GPU, where they get big grids, and the shaped drum on a CPU thread. The snare, kick, toms, strings and piano have no
  GPU engine (`cpuOnly`) and play on CPU threads whatever the switch says. With the whole kit ringing the two engines share the work. Auto keeps to the
  CPU's budget: the shaped drum goes there only if the CPU voices (what they use, measured, or
  `cpuCost` in their specs until they have run) leave room for it within 70% of the threads the pool has, else to
  the GPU. From there a solver (`app/solver.js`) improves the whole kit a move at a time, at quiet moments: a
  finer grid, or the other engine, where it sounds nearer the offline render (`app/quality.js`, measured) for
  the least CPU, while there is room; overloaded for three seconds (the busiest thread above 90%, or all of them
  above 85%; the GPU busy for more than 95% of the time, by its own clock where the browser tells it), it steps the busiest piece's grid down, moves it
  (a grid) to the GPU, or lowers the simulation rate, and keeps it so until the engine choice changes. A piece no setting lets a CPU thread play in time is left as it is, and the page says so: on
  a slower computer, the hi-hat without a GPU. On its smallest grid (72×72) one browser thread of a Ryzen 9 9900X plays it at 1.15 times
  real time at 48 kHz and 1.36 at 40 kHz. With the whole band ringing at once it manages 0.70 at 48 kHz, and that is not for want of
  cores or memory: eleven hi-hats with a core each run at about 1.1. But Windows (on its balanced power plan) puts even two busy
  threads on the two halves of one core, where each gets 0.66, and a page can't choose its cores, as the native engine does. More
  threads for the hi-hat would do it, as natively, but they need shared memory, which a browser gives only to pages served with two
  headers (cross-origin isolation), never to a file opened from disk.
- **MIDI:** Connect asks for Web MIDI and plays the kit from an electronic drum kit, by the General MIDI drum
  map: kick, snare and side stick and rim shot, the six tom notes (two to each tom), hi-hat closed, open and
  pedal, crash, china and splash, ride and bell. Controller 4 moves the hi-hat pedal. Each stroke is placed on the audio
  clock at its own time stamp plus the output delay, so a roll keeps its spacing. Inside an embedded page the browser may refuse MIDI; the downloaded page works.
- **Sleeping voices:** a voice that has been silent (below -100 dB) for half a second with nothing driving it
  (no hit under way, no finger, the hi-hat rod at rest) stops simulating until the next hit, finger, pedal or
  control change. A kit of mostly quiet instruments then costs little on either engine.
- **One GPU kernel for the kit** (`runtime/src/wgsl.cpp`): GPUs run separate dispatches one after another,
  even inside one pass (an RTX 2080 Ti played drum, cymbal and hi-hat together at 0.67× real time however
  they were submitted). So each voice's kernel is a function, `run_i`, and one entry point
  sends each workgroup to its instrument: every GPU voice runs in a single dispatch, side by side (1.30× real
  time on the same card), costing about its slowest instrument rather than the sum. The voices' arrays are
  regions of three shared buffers; adding or removing a voice recompiles the kit and copies the others' state
  across, so they keep ringing. A voice with nothing to do runs 0 steps. Two-plate voices go first, since their
  workgroups wait for each other and must run at the same time. The meter shows the whole kit's GPU time.
- **A pool of threads for the CPU voices** (`app/pool.js`, `cpu/voice-worker.js`): as many threads as the
  machine has cores to spare (less the page's and the audio thread's; at most twelve). Each CPU voice opens a slot
  in one: a thread of its own while there are threads to spare, then the one with the most room, so the kit's
  instruments use the CPU's cores side by side without more threads than cores. Each voice sends its samples
  over a MessagePort straight to a player in the worklet, which says after every block how far playback has got. The worker stays about
  11 ms ahead (more after a dropout, creeping back), and knows from that report which audio time each sample
  is for, so timed hits land on time. On a Ryzen 9 9900X (24 logical cores) drum, crash cymbal and hi-hat
  together went from 1.19× real time on one thread to 2.00× on a thread each (the slowest, the hi-hat, alone
  2.39×; the dev build's benchmark, with an earlier and lighter hi-hat). Where a frame refuses
  workers (or with `#threads=0`) the voices simulate in the audio thread as before. (One shared-memory mix
  worker instead was no faster and dropped out more, and needed a specially served page.) Natively (`resonant render`, the Python module) a grid voice too slow for one thread's share also has
  its rows split across up to six threads on one die, with the same bytes: the 8 s
  groove renders in 1.01 s on all threads, against 1.50 s with a thread a voice (measured with an
  earlier and lighter hi-hat; now: docs/headless.md "Speed").
- **Only the grids on the GPU:** the kick, toms, bass and guitar had GPU kernels too, and lost them. Each sample their few hundred
  modes meet seven times or more (the air, the beater, a fret), and a GPU's threads spend their time waiting for each other
  there, not on arithmetic. Times real time, native, one thread of a Ryzen 9 9900X against an RTX 5070 Ti:

  | | CPU thread | GPU |
  |---|---|---|
  | kick | 11.9 | 2.0 |
  | toms, 10" and 12" | 16.9, 14.9 | 3.1, 2.7 |
  | floor tom | 6.7 | 0.9 |
  | bass | 39.4 | 2.5 |
  | guitar | 34.3 | 1.1 |
- **What the microphone hears on the GPU** (`runtime/gpu/ear.wgsl`): a plate is one workgroup, on one of the GPU's
  many cores, but the microphone's sums of one sample need nothing of the next, so they run after the plates' batch,
  spread over the whole GPU. For 10.7 ms of sound on an RTX 5070 Ti that took the hi-hat (72×72) from 8.9 to 7.8 ms
  and a cymbal (48×48) from 7.1 to 5.7. The plates leave their speeds in a ring that holds 35 ms of a batch, so a
  page that comes round less often gets its sound in two or three batches.
- **Voices share a thread's WebAssembly:** each voice keeps its state in its own slot of the engine
  (`runtime/engine/engine.cpp`), so one instance per thread holds as many voices as the pool gives it.

## The room

The band can play in a room ([its settings](notation.md#the-room)): a box whose size, surfaces and distance to the
listener are all that is set. How long it echoes and how loud follow from them (`runtime/src/room.cpp`).

- **Straight:** each instrument as the mix has it, at its level and pan. That is how loud it is heard at `distance`.
- **The first reflections**, one off each surface, each from the instrument's mirror image in it: later and softer by how
  much farther that is, to each ear. The band stands three metres across (less in a narrow room), a piece by its pan.
- **The later ones** are waves that run between the six surfaces. Each pair has a line each way, as long as the two are
  apart, all of them scaled so that sound goes 4V/S between surfaces on average, as it does in a room. What meets at a
  surface is scattered to the other five with nothing lost or gained, by their areas, less what the surface takes. (A
  scattering delay network: De Sena, Hacıhabiboğlu, Cvetković and Smith, 2015.) The ears hear each wave from where on the
  surface it lands, as loud as it is in a room full of sound.
- **What a surface takes**, by octaves from 125 Hz to 8 kHz, is from published measurements; what the air takes, from ISO 9613-1.

It is held against two sums (`test/runtime/room.test.js`): Eyring's formula, which has sound going every way at once, and
every mirror image one by one, which has nothing scattered. Real rooms are between the two, and so, nearly everywhere, is
this one: in eight rooms from 4 to 40 m, hard and soft. Its loudness is within about 5 dB of the formula's, mostly closer.
One thread plays it at over 100 times real time, and a room gone quiet costs nothing.

What it leaves out: a small room's own low resonances are only roughly in it, a small bare one rings more like metal than
it should, there is no furniture, and the instruments sound alike in every direction.

## Known limits

- One GPU workgroup holds a plate (32 KB of workgroup memory), so the cymbals' GPU grids are at most 64×64 and the
  hi-hat's, a workgroup for each of its two, 96×96. One GPU compute unit does a plate's work: other GPU jobs
  (training) compete with it. The load meter says when that is happening.
- The CPU cymbals run in real time only on smaller grids than the GPU's. Every
  grid plays the same plate (its stiffness, losses and stretching per cell scaled
  to its cells' size), so a coarser one keeps the plate's tones and its wash and
  loses only the tones above its finest wave. Auto's solver chooses each piece's
  backend and grid size for the whole kit, by what each choice sounds like
  (measured against the offline renders, a whistle counted against it) and the
  room the CPU and GPU have, and steps sizes, backends and then the simulation
  rate down when overloaded.
- The crash and the ride stretch by a local model, not full von Kármán plate theory,
  and their dish is a cap curved the same all over, which holds all its stiff motion by one spring. Real ones curve
  unevenly: dished as deep as they are, ours would gather its tones at one pitch, so the fits chose plates only 3 to 4
  mm deep. The bell bends the plate's stiffness, not its shape in the air. One native thread
  (Ryzen 9 9900X) plays the crash at 5.5, 3.6, 1.8 and 0.85 times real time on 36², 48², 56² and 64², the ride at 5.4, 3.6, 1.7 and 0.9;
  the GPU (an RTX 5070 Ti) takes about 14 ms for 10.7 ms of a 64² cymbal, so live the page plays the crash on 52², at one step
  a sample, and the ride on 48², as on a CPU. (Its tap is so quick that from 50² to 60², at two steps a sample, it is
  some 6 dB too bright at 8 kHz; on 48² it is within 3 while it is struck.)
- A native render whose grid is split across threads slows badly when other programs hold some of the
  cores: the threads wait for each other by spinning, and a descheduled one stalls the rest every step. With a
  game running, a 4 s score took minutes at the default thread count and 8.5 s on one thread
  (`--threads 1`, or `threads=` in Python, avoids it).
- The grid instruments' steps exist twice, in C++ and in WGSL; `test/runtime/gpu.test.js` keeps them in agreement.
- Nothing above half the simulation rate is heard (16 kHz at 32 kHz).
- The hi-hat's cymbals are dished as the crash and ride are, with the same limits. Pressed together, their chattering
  rims are chaotic, so the GPU and the CPU agree on a stroke's first samples and its level, not every sample
  (`test/runtime/gpu.test.js`).
- The kick's shell does not vibrate, and the beater makes no sound of its own. Its front mic hears only the heads' and port's
  pumping. Exterior air loading is only the room networks and each shape's own air, not a full radiation solution, and
  the heads are perfectly flexible.
- The whole kit is about at real time on either engine when everything rings at once (crash, ride, hi-hat,
  snare, toms and kick together): on the GPU the kit's kernel is as slow as its slowest instrument (the
  cymbals and hi-hat); on the CPU a page's threads share cores (above, Auto). Sleeping voices make ordinary
  playing much cheaper.
- The snare's wires move up and down only, and lie on the head's own motion: they neither slide along it nor weigh it down between
  strokes. Their buzz changes with how high the bottom head goes, so the page's live snare is darker than an offline render.
- The kick, and the toms' and snare's finer shapes (j of 20 and more), keep only the modes symmetric about the latest stroke's
  direction: a stroke at a new angle turns their motion to it (and the mic over the head with it), so two strokes at
  different angles don't ring side by side as they would on a real head. The toms' and snare's low shapes stay where the lugs put them.
- The toms' sizes are taken, not measured: the recordings' notes don't give them. Against the recordings, a hard stroke on
  the high tom fades too slowly (7 dB less by 0.4 s), and the stick is too bright at 8 kHz (up to 10 dB).
- Tested in Chromium. Safari and Firefox are untested.
