# How the instruments work

The physics of each instrument, how the engine plays them together, and where they still fall short. For
scores, the command and Python see [headless.md](headless.md); for building and testing,
[development.md](development.md).

## The instrument language

The per-cell update is a common subset of WGSL and C, parsed and checked before
code generation, so mistakes are reported with the instrument name, line and column.

| Syntax | Meaning |
|---|---|
| `let x = …;` / `var x = …;` | immutable / mutable local |
| `U(dx,dy)` | displacement at a neighbour, `\|dx\|,\|dy\| ≤ 2` |
| `PREV` | this cell's previous displacement |
| `F_name(dx,dy)` | per-cell constant field (declared in `fields`) |
| `C_name` | value carried to the next step (declared in `carries`) |
| `$name` | instrument parameter (declared in `params`, set by `setParams`) |
| `hitF`, `fingerDamp`, `fingerForce` | excitation from the engine |
| `un = …;` | the new displacement (required) |
| `exp sin cos sqrt abs max min`, helpers | functions |

Numbers must be floats (`2.0`, not `2`). Helpers are small pure functions
(`let … ; return …;`) that may use parameters but not the grid.

The instrument's geometry is in the same language (`spec.geometry`,
`src/lang/geometry.js`): its outline and per-cell fields as bodies of a cell's
place `x, y` (in instrument radii) ending in a `return`, with `atan2`, `hypot`,
`pow`, `floor` and `spot(x, y)` (a fixed pseudo-random number for a place) as
well. They run when a grid is built, in JavaScript and in the C++ runtime.

### Adding an instrument

Create `src/instruments/<name>.js` exporting a spec like `drum.js` or
`cymbal.js` — grid sizes per backend, steps per sample, parameters, fields,
carries, geometry, `setParams`, hit and finger settings, the `update`, and its
`controls` — and add it to `src/instruments/index.js`. The controls
(`instruments/controls.js`) are a list of sliders, choices and held buttons,
each naming the setting it sets (what `setParams` reads), its default, its
labels, and what a change does (new parameters, a rebuild, the next hit, or a
method of the voice); the page draws them for the instrument on show and keeps
each instrument's values, with no page code of its own. The build generates both backends; the unit
tests check that it parses, generates and compiles; add a scenario to
`test/reference/make_golden.py` (and the matching equations to `reference.py`)
for a reference check, and to `test/runtime/gpu.test.js` for GPU/CPU
equivalence.

## Simulation rate and steps per sample

The page simulates at a chosen rate (32, 40, 44.1 or 48 kHz) and resamples to
the sound card's rate (`dsp/`: 32-tap Kaiser polyphase, in WebAssembly, better
than −78 dB in band). Every instrument parameter is defined per 48 kHz sample
and scaled by the steps per 48 kHz sample (`engine/params.js: stepScale`), so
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

## The snare

A 14" head with snare wires lying against it (`instruments/snare.js`), on both engines from the one update.
Each cell under the wires (the middle band of the head) carries a bit of wire: a light mass that the strainer
holds up against the head (a spring towards a rest just past the head) and that can push the head but never pull
it. A soft stroke moves the head less than that preload, and the wires ride along with it. A firm one throws the
head away faster than the wires can follow, and they slap back, over and over and out of step from cell to cell:
the buzz, louder and longer the harder the stroke, and longer with a loose strainer. Each cell's bit of wire
rings at its own frequency (spread over a factor of six), so the slaps land out of step and make a noise above
2 kHz rather than a thud on the head's tone; the head keeps its high partials longer than a tom's for them.
A slap loses some of its energy (`dc`, a loss while a wire is pressed into the head) and the strainer presses
firmly, so the wires settle within a few tenths of a second, before the head's note has died.
Snares off removes them.
The mic hears the head's velocity (a close mic), which carries the buzz. One head stands for both: on a real
snare the wires touch the bottom head, which the air in the shell drives from the struck one.

## The kick drum

A kick about 20 inches across and 13 deep: two Mylar heads, the air in the shell, a pillow, an optional port in
the front head, the room, and a beater on a pedal (`src/kick`, `instruments/kick.js`). Its values were fitted to a
recorded kick, struck hard twice and heard from inside and out: Naked Drums by Wilkinson Audio
(https://github.com/sfzinstruments), licensed CC-BY 4.0. One drum's values serve both strokes and both mics; the size is
what the fit settled on, not a measurement. The recordings themselves are not in this repository.

- **Heads** are the exact modes of a circular membrane fixed at the rim (Bessel
  functions), up to 14 kHz on the batter and 2.5 kHz on the front head, with uneven lugs mixing the low ones (as the
  toms' do, below). Modes the beater barely reaches are left out (at most 1,200 in all).
- **The air on the heads**: a shape finer than the sound's wavelength holds the air near it, so each head mode is
  heavier by the air on its two sides (`airMass` in `kick/model.js`), and lower.
- **Air in the shell** is the cylinder's pressure modes up to 1.5 kHz, including
  the uniform one (the air spring between the heads), coupled to both heads
  through closed-form overlap integrals in a symmetric form.
- **Port**: the air plug in the hole is a piston with the plug's inertance and loss.
- **The pillow** (Muffling) lies against both heads and in the air. It is soft, a dashpot behind a spring: it drags on
  motion slower than its own rate (80 Hz) and only gives with what is faster, so the highs ring on. In the air its loss
  grows as the frequency's square.
- **The foot** stays on the pedal: it catches the beater about a centimetre off the head as it comes back, and leans it on the
  head again. So the beater's 0.3 kg rides on the head, and its weight sets the thump (about 35 Hz) as much as the
  tension does: over its whole range the tuning moves it only from 35 to 38 Hz. Before it settles the beater
  bounces, some 100, 150 and 200 ms after the blow.
- **Beater**: a nonlinear felt or plastic contact (Hunt–Crossley), solved implicitly each step. A new stroke starts from
  the head's surface wherever its ringing has it. It lands in the same place every time, as a beater on its pedal does.
  The finger buries the beater: the foot pushes it into the head and the leg soaks up the motion.
- **Room**: passive networks on each head's volume velocity give radiation
  loading and damping: the compressing modes radiate well and die fast; the boom radiates as a dipole, weakly, and lasts.
- **The mic inside**, 17 cm off the batter, hears the pressure in the shell from the air's own modes, and above 1.5 kHz the
  batter itself (Rayleigh's integral, with the time sound takes from each point of the head). It is a real mic, not a
  perfect one: its diaphragm stands on a spring and the air leaks round behind it, so it loses the lowest tones, two
  first-order high-passes at 37 Hz (`mic` in `src/parts/components.js`, `micCut`). That is a fitted property of the microphone, not of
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
range, with a drumstick for the beater, and with the same uneven lugs, losses and mics as the kick (`whole` in `kick/model.js`). The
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
  s of 0.2 ms in the high tom and 2 ms in the low one. It is solved with the step (`tensionModulation`), so it can only take energy out.
- **Where the stick lands** (the kick's beater too): the page works out, for each stroke, how hard that spot
  pushes each batter mode (the mode's mean over the stick's tip, `strikeWeights` in `kick/model.js`), and the
  engine takes them at that stroke's sample. A centre stroke sets mostly the rings going (the m = 0 modes), one off the
  centre the nodal-diameter modes too. The model keeps every mode a stroke anywhere could reach.
- **The mics over the head** (over the kit, the default, where the recordings' was; or close): Rayleigh's integral over the
  batter with the time sound takes from each point to the mic. A mode rings at one frequency, so a delay turns its
  phase: the pressure is a weighted sum of the modes' accelerations and velocities. The mic 1 m in front hears only the
  heads' pumping (the m = 0 modes), so it can't tell where a stroke landed; those over the head hear every mode. For a
  stroke at angle phi each finer mode's weight is that at angle 0 times cos(m (psi - phi)). When the weights change, the
  mic's last readings are read again through the new ones, or its acceleration would jump.

## The crash and the ride

Two hammered bronze plates (`instruments/cymbal.js`), each with values fitted to recorded strokes (`SHAPES` there), on
one update. The Kind control picks which.

- **The plate** is stiff at the bell and softer from its edge out to the rim, unevenly: a fixed draw of thick and thin
  spots (`instruments/hammered.js`) stands for the hammering, so every grid plays the same cymbal. Its middle rests on
  a soft felt, which holds it up and rubs it; its rim is free (a ring of cells outside the plate, `edge: 'free'`), with
  bronze's Poisson ratio in the bending. Once the stick has left, only the stand
  pushes the plate as a whole: the felt under its middle, and a spring that brings it back level at 3 Hz, below hearing. (Freer, it
  swung so far that single floats rounded its highs into a hiss, loud with the Wash at 0.)
- **It is dished** (`engine/shell.js`). A cap of height H and radius a has to stretch to bend, except in the shapes
  r^n cos nθ, which it bends in freely. So all its other motion is held by a spring, at c · 2H/a² radians a second (c:
  sound in bronze, 3600 m/s). The free shapes up to n = 10 are found once a sample and carried on in a straight line
  between.
- **What it loses:** a little at every frequency, to the metal and the air more as the frequency rises, and to heat
  flowing between the face that is squeezed and the one that is stretched, which levels off once a bend is too quick
  for the heat to cross.
- **The stick** (`engine/stick.js`) is a hickory 5A: a tip that lands at a speed and presses the plate through a spring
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

The kernels step each cell by how far it moves, not as twice its place less its last one: in single floats that
rounded enough for a plate free to tilt to tip slowly over, and a fit made with it was fitted to the rounding.
`test/reference/reference.py` is the same physics written again in NumPy in double floats; the engine matches it.

The Wash control sets the stretching: an energy added to the plate,
time-stepped so that it can never make the plate unstable
(`src/engine/coupling.js`):

- **Local stretching.** Each cell stores membrane strain energy from its own
  slope: V = γ/2 · Σ q², q = |∇w|²/2 with central differences. Only the metal stretches, not the ring of cells outside a cymbal's
  free rim (`coupling.metal`), or the rim would hang on springs to thin air. Because V is a
  sum of squares, a scalar auxiliary variable (SAV) step keeps a modified energy
  that can only fall, however hard the plate is hit. Central differences see the
  grid-scale ripples as flat, which keeps the SAV variable in step with the
  motion; the variable is also restarted when the strength changes, kept
  non-negative, and pulled down if it drifts high (each guard only removes energy).
- **Cost.** One workgroup-wide sum per step on the GPU, everything else from
  workgroup memory.

## The hi-hat

Two 14 inch cymbals facing each other, drawn side by side (top left, bottom
right), in one grid (`instruments/hihat.js`). Each is the cymbal's plate with
its stretching crash; what is new is in the engine:

- **Contact.** The top cymbal's cell (i, j) faces the bottom one's at
  (i + G/2, j) (`spec.contact`). After each step's update, every facing pair
  whose cells would overlap is pushed apart by a stiff Hertz-like force
  (F ∝ overlap^1.5, plus a small viscous part), solved implicitly per pair:
  Newton on the overlap, which comes down onto the root without overshooting
  (the equation is convex), a fixed 4 steps in both backends. Overlap stays a
  fraction of a millimetre under full pedal pressure. The contact has to be
  solved every step: once a sample (one third as often) went unstable when
  pressed, at any stiffness that still sounded right.
- **Losses where they meet:** a rubbing loss on touching cells, and the air
  squeezed between the cymbals (squeeze film), which damps their relative
  motion roughly as 1/gap³ — negligible when open, strong when half-open. It
  counts no gap as narrower than 0.8 mm: the rims aren't true, so the air always
  has a way out. Felt washers damp the plates near the clamp.
- **Shut**, from where the edges touch to half a millimetre below, the trapped air
  leaking out and the squashed felts stop the whole face, low tones too: 60 dB
  in 0.7 s. And the cymbals are held together: solved after the step, the
  contact's spring drains what moves against it, and cells rattling on it lost
  their highs in under 0.2 s, where real closed hats' ring 0.3–0.45. So shut it is
  100 times as stiff (`shutK`: held cells move as one and lose nothing), and the
  rubbing, viscosity and squeeze film fade out (`engine/contact.js`). Reading the
  spring before the step instead drains nothing either, but on coarse grids the
  hat then whistled on by itself. All of it is 0 until the edges touch: open and
  half-open play the same samples as before.
- **A pedal already down** when a voice starts presses the cymbals from where they
  just touch. Begun pressed, at rest and so through each other, they sprang apart
  with a bang louder than any stroke.
- **Pedal.** The top cymbal is clamped at its centre to the rod; the bottom
  one sits on the stand. The rod is an actuator in the parameter block
  (critically damped towards the pedal's target, evaluated per step in both
  kernels). The top cymbal is simulated in the rod's frame: it feels the rod's
  acceleration as a body force, and the rod's position enters the gap. The
  rest gap follows the cymbals' bow towards each other, and the bottom one is
  tilted, so the edges meet first on one side (half-open slosh).
- **GPU: one workgroup per cymbal** (`engine/wgsl-split.js`), each holding a
  half of the grid (and three rows more above and below, for the free rims'
  ring), so a grid can be 88 rather than the 64 one workgroup could hold (with
  pinned rims, 64 sounded much too clean). The two workgroups meet at a barrier
  every step, a few µs whatever the grid, so the step count sets the cost, and
  the stiffened hat needs 19 steps a sample on 88², 10 on 64², 6 on 48². On an
  RTX 5070 Ti the GPU kit with a hat stroke every quarter second ran half-open
  (the plates touching, so every step swaps and solves the contact) at 0.64×
  real time with the hat on 64², 0.78× on 56², 1.21× on 48². So offline renders
  take 88² and the GPU plays 48² live, 2.9 dB from the offline render by Auto's
  measure (`src/app/quality.js`), as near as the CPU's 48². Each step the
  facing cells' values are swapped through a storage buffer, with a spin
  barrier between the two workgroups — about 2 µs a step, whatever the grid.
- **Skipping work that can't matter** (`spec.schedule`, decided per batch from
  the last state read back): the swap and contact while the cymbals can't come
  within 1 mm of each other, and the crash while they are apart and its
  stretching is under 0.1% of the bending stiffness (0.3% until the hat was
  stiffened, which then cut the wash so early that the 48² GPU hat rang as bare
  tones) (the crash stays on whenever
  they touch: a closed hat's pressed shape is stiffened by it). On an RTX 2080
  Ti at 48 kHz and grid 88 (GPU time alone, measured at 4 steps a sample, before
  the hat was stiffened: it takes 19 now): pressed shut 1.15×
  real time, half-open with everything on 1.4×, open and ringing 2×, idle 4×.
  48 kHz is the hi-hat's cheapest rate: its step rate is fixed by its highest
  frequencies, and lower rates round up to more steps per sample (at 4 steps
  a sample at 48 kHz, 40 kHz took 6 and 32 kHz 8).
- **Free rims.** Each plate is held only at its middle: the bottom's centre on
  the stand, the top's on the clutch's felts (a soft spring, `FELT`), so the top
  rocks and both rims swing. The grid keeps a ring of zero-stiffness cells round
  each plate (`edge: 'free'` in its geometry) and the bending has brass's
  Poisson ratio (0.3, the twisting term `gauss` in the update): without it a
  free rim sags at no cost. The rims are a few tenths of a millimetre uneven
  round their circle (`RIM_WAVE`). So a stroke swings the top's rim about 3 mm
  into the bottom's, and half-open they chatter in scattered places: the sizzle,
  which rings on after a crash's wash would have gone.
- **Stiffness:** set free, the plates' tones fell 1.4 octaves, so they are 4.7
  times as stiff as the cymbal's (`STIFF` in `instruments/hihat.js`): their
  lowest tones are two-lobed bends at 180–250 Hz, then a group at 400–450 Hz.
  The wash (`vk`) and the stiffness's own loss (`s1`) were raised with it. It
  takes 19 steps a sample on 88², 6 on 48².
- **Controls:** Pedal (open … pressed), the Foot (button or hold F) for a fast
  close: the chick. Thickness, Wash, Damping as for the cymbal.
- **Units:** displacement 0.14 per mm, set so a full stick hit moves the edge
  about 1.5 mm; the open gap is 9 mm and full pedal presses 2 mm past touching. The gap
  closes fast at first (as (1 − pedal)²): half-open, where they sizzle, is about 0.6, and from 0.75 they are shut.

## The bass

A 34-inch-scale electric bass (`src/strings`, `instruments/strings.js`): four roundwound strings, E A D G, as modes.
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
  that saturates smoothly, and a cabinet. The amp is C (`dsp/dsp.c`): in a CPU voice's thread, or the audio thread for the GPU.
- **Engines:** the `bass` assembly (`parts/strings.js`) on the CPU (about 24× real time in a thread) and on
  the GPU (in the kit's kernel). The host computes a string's tables for each fret in double precision and
  writes them to the engine's next arrays before the batch whose event switches to them.
- **Pitch in float32:** every mode advances as u' = 2u − u_prev − K1 u + K2 u_prev, K1 = 2 − 2R cos ωh and
  K2 = 1 − R² kept apart from the 2 and the 1: stored as A1 = 2 − K1 they lose the low modes' pitch to
  rounding (cents at 40 Hz). The C compiler is kept from folding it back (`pa_step`).

## The guitar

A 25.5-inch-scale electric guitar with two humbuckers (`instruments/strings.js`, the same `src/strings` as the
bass): six strings of a light set, three wound and three plain (the plain G is the stiffest), about 770 modes up
to 12 kHz. All six are fitted as the bass's are, to a real guitar's open strings straight from the pickups
(Karoryfer's Black and Green Guitars, CC0). Its strings can meet the six frets past the finger (more made no difference).

- **Chords:** the number row strums chords (at first 1–5 power chords E5 G5 A5 C5 D5, 6–0 open chords Em G C D Am), down
  from the low strings, or up with shift: string by string, 6 to 20 ms apart (closer the harder the strum), never
  quite evenly, each a little lighter than the one before. Strings outside the shape are damped by the fretting hand.
  Muted (S, `mute` in a score, `x` in a pattern), a strum is a scratch, on the strings of the chord before: a click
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

## Playing a kit

Every instrument that has been played stays alive as a **voice** (in the engine's session), whichever engine runs it:
the grid on the GPU with modes on the page, the grid and modes on the CPU, or a modal assembly (the two-head
drums, the strings) on either. Every kind has a CPU and a GPU voice (`runtime/src/session.cpp`,
`gpu_voices.cpp`); the CPU side (`runtime/src/sim.cpp`) runs in a worker or the worklet. The modal GPU voices
share one batching core (`GpuModal`): events at their samples, lowered into table writes and kernel events, a
batch cut short where two events would write the same tables.
The kit's pieces are listed in `src/core/kit.js`: each is an instrument with a preset (the crash and ride are both
the cymbal, a 17" one 0.7 mm thick and a 21" one of 1.6 mm), a mic, a level and pan, a key and its General MIDI
notes; the picker, the key hint and the MIDI map all come from it. The page's view is the whole kit
(`app/kit-view.js`: each piece's own picture, laid out as the drummer sees it, with where it runs; a click plays
the piece under it and selects it) or one piece large (a click on its name, or `#view=piece` in the address). The
selected piece's controls and readouts are in the panel; the others keep sounding and keep their own settings. The audio
thread (`cpu/worklet.js`) mixes all voices, each at its level and pan as the drummer hears them, and the mix
gets a small room (Freeverb's combs and allpasses; the Room control), a DC blocker and a look-ahead limiter
(`dsp/`). Everything per sample after the simulations runs in WebAssembly: the CPU voices do their own pickup,
amp and rate conversion in their thread; the GPU voices send the page their raw samples and the audio thread
does it for them, so the page does no per-sample work.

- **Keys:** J kick, K snare, L hi-hat, ; crash, ' ride, U I O the toms, F the hi-hat foot; with shift,
  softer. They play their piece wherever it is (building it the first time), whatever control has focus.
- **Songs** (`app/player.js`): the page plays a score live on the kit, three of `examples/` or one you open (its
  format: [headless.md](headless.md)), and you can play along. The engine reads it as the native renderers do,
  mistakes included; each event goes to its voice about a tenth of a second early, with its time. What the song sets
  (the hi-hat's pedal, say) goes back when it is over.
- **Gestures** (`instruments/gestures.js`): what a performer does to an instrument, as against its controls:
  strike, press (the finger), for the hi-hat pedal and foot, and for the bass and guitar note and chord.
  An instrument lists the gestures it takes. Keys, the pointer, MIDI and the controls that are really gestures
  (the pedal slider, the foot button) all become timed gesture events for a piece, and a voice takes them through
  one method. The pieces' MIDI notes and controllers map to gestures (`kit.js`: the hi-hat's pedal note is the
  foot down and up, controller 4 its pedal).
- **Ramps** (`engine/params.js`): an instrument names the parameters that should glide (`ramps`: the drums'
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
  on the GPU, where they get big grids, the drums (snare, kick, toms, the shaped drum) on CPU threads, which play
  them at several times real time. With the whole kit ringing the two engines share the work. Auto keeps to the
  CPU's budget: a CPU-preferring instrument goes there only if the CPU voices (what they use, measured, or
  `cpuCost` in their specs until they have run) leave room for it within 70% of the threads the pool has, else to
  the GPU. From there a solver (`app/solver.js`) improves the whole kit a move at a time, at quiet moments: a
  finer grid, or the other engine, where it sounds nearer the offline render (`app/quality.js`, measured) for
  the least CPU, while there is room; overloaded for three seconds (the busiest thread above 90%, or all of them
  above 85%; the GPU's batches above 95% of their sound's time), it steps the busiest piece's grid down, moves it
  to the GPU, or lowers the simulation rate, and keeps it so until the engine choice changes (docs/native.md
  step 14).
- **MIDI:** Connect asks for Web MIDI and plays the kit from an electronic drum kit, by the General MIDI drum
  map: kick, snare and side stick and rim shot, the six tom notes (two to each tom), hi-hat closed, open and
  pedal, crash, china and splash, ride and bell. Controller 4 moves the hi-hat pedal. Each stroke is placed on the audio
  clock at its own time stamp plus the output delay, so a roll keeps its spacing. Inside an embedded page the browser may refuse MIDI; the downloaded page works.
- **Sleeping voices:** a voice that has been silent (below -100 dB) for half a second with nothing driving it
  (no hit under way, no finger, the hi-hat rod at rest) stops simulating until the next hit, finger, pedal or
  control change. A kit of mostly quiet instruments then costs little on either engine.
- **One GPU kernel for the kit** (`engine/wgsl-kit.js`): GPUs run separate dispatches one after another,
  even inside one pass (an RTX 2080 Ti played drum, cymbal and hi-hat together at 0.67× real time however
  they were submitted). So each instrument's kernel is rewritten into a function, `run_i`, and one entry point
  sends each workgroup to its instrument: every GPU voice runs in a single dispatch, side by side (1.30× real
  time on the same card), costing about its slowest instrument rather than the sum. The voices' arrays are
  regions of four shared buffers; adding or removing a voice recompiles the kit and copies the others' state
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
  2.39×; the dev build's benchmark, before the hi-hat was made 1.7 times as stiff, which doubled its work). Where a frame refuses
  workers (or with `#threads=0`) the voices simulate in the audio thread as before. (One shared-memory mix
  worker instead was no faster and dropped out more, and needed a specially served page: docs/native.md step
  11.) Natively (`resonant render`, the Python module) a grid voice too slow for one thread's share also has
  its rows split across up to six threads on one die, with the same bytes (docs/native.md step 12): the 8 s
  groove renders in 1.01 s on all threads, against 1.50 s with a thread a voice (measured before the hi-hat
  was stiffened to its real pitches: it takes 2.1 times the work since, and the groove about 1.4 times the
  time, docs/headless.md "Speed").
- **Kick and toms in the kit's kernel:** the two-head modal kernel (`kick/wgsl.js`) is one of the kit's
  workgroups too: on the RTX 2080 Ti the whole kit, eight instruments (drum, cymbal, hi-hat, snare, kick and
  three toms), runs at about 1× real time with every one of them ringing at once, no slower than the four grid
  instruments alone. Each modal workgroup keeps its modes' coefficients and previous step in registers and the
  heads in workgroup memory; the air's coupling goes out in 32-entry chunks, a subgroup each. Alone, a kick
  runs at 1.5× real time on that card (a CPU core: 3.8×), a floor tom 1.55×, a 10" tom 1.9×. Its time goes on
  the seven workgroup barriers each sample needs, not on arithmetic.
- **Voices share a thread's WebAssembly:** each voice keeps its state in its own slot of the engine
  (`runtime/engine/engine.cpp`), so one instance per thread holds as many voices as the pool gives it.

## Known limits

- One GPU workgroup holds the grid, so GPU grids are at most 64×64 (32 KB of
  workgroup memory), and one GPU compute unit does all the work: other GPU jobs
  (training) compete with it. The load meter says when that is happening.
- The CPU cymbals run in real time only on smaller grids than the GPU's. Every
  grid plays the same plate (its stiffness, losses and stretching per cell scaled
  to its cells' size), so a coarser one keeps the plate's tones and its wash and
  loses only the tones above its finest wave: above about 11 kHz on 28×28, 18 kHz
  on 36×36, none under 20 kHz from 44×44. Auto's solver chooses each piece's
  backend and grid size for the whole kit, by what each choice sounds like
  (measured against the offline renders, a whistle counted against it) and the
  room the CPU and GPU have, and steps sizes, backends and then the simulation
  rate down when overloaded (docs/native.md steps 14 and 15).
- The crash and the ride stretch by a local model, not full von Kármán plate theory,
  and their dish is a cap curved the same all over, which holds all its stiff motion by one spring. Real ones curve
  unevenly: dished as deep as they are, ours would gather its tones at one pitch, so the fits chose plates only 3 to 4
  mm deep. The bell bends the plate's stiffness, not its shape in the air. One native thread
  (Ryzen 9 9900X) plays the crash at 2.8, 1.4, 1.1 and 0.7 times real time on 36², 48², 56² and 64², the ride at 2.9, 1.4, 0.9 and 0.6;
  the GPU (an RTX 5070 Ti) takes about 14 ms for 10.7 ms of a 64² cymbal, so live the page plays them on 48², where the
  whole kit takes 7.2. The
  hi-hat, since its free rims, about 0.3 of a native thread on 42×42, 0.45 on
  48×48 and 0.9 on 56×56.
- A native render whose grid is split across threads slows badly when other programs hold some of the
  cores: the threads wait for each other by spinning, and a descheduled one stalls the rest every step. With a
  game running, a 4 s score took minutes at the default thread count and 8.5 s on one thread
  (`--threads 1`, or `threads=` in Python, avoids it).
- The engine skeleton (hits, finger, mic, energy) exists in two hand-written
  forms, WGSL (`engine/wgsl.js`) and C (`engine/c.js`); the browser tests keep
  them in agreement.
- Nothing above half the simulation rate is heard (16 kHz at 32 kHz).
- The hi-hat's cymbals are flat plates (no bell, no cone), so only the outer
  rim band ever meets, and what stops the rest of the face when they are shut is
  one loss, the same everywhere. No friction along the surfaces. There is no
  modal hand-off: contact is always possible. Pressed together, the chattering
  rims are chaotic, so the GPU and the CPU agree on a stroke's first samples and
  its level, not every sample (`test/runtime/gpu.test.js`).
- The kick's shell does not vibrate, and the beater makes no sound of its own. Its front mic hears only the heads' and port's
  pumping. Exterior air loading is only the room networks and each shape's own air, not a full radiation solution, and
  the heads are perfectly flexible.
- The whole kit is about at real time on either engine when everything rings at once (crash, ride, hi-hat,
  snare, toms and kick together): on the GPU the kit's kernel is as slow as its slowest instrument (the
  cymbals and hi-hat); on the CPU a thread each still contends for memory. Sleeping voices make ordinary
  playing much cheaper.
- The snare has one head with the wires against it (no air-coupled bottom head); the wires are lumped per
  cell, with no tension along them.
- The kick, and the toms' finer shapes (j of 20 and more), keep only the modes symmetric about the latest stroke's
  direction: a stroke at a new angle turns their motion to it (and the mic over the head with it), so two strokes at
  different angles don't ring side by side as they would on a real head. The toms' low shapes stay where the lugs put them.
- The toms' sizes are taken, not measured: the recordings' notes don't give them. Against the recordings, a hard stroke on
  the high tom fades too slowly (7 dB less by 0.4 s), and the stick is too bright at 8 kHz (up to 10 dB).
- Tested in Chromium. Safari and Firefox are untested.
