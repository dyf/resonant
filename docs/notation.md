# The music notation

A plain text that says what each piece of the kit plays: bar by bar, beat by beat, and how many milliseconds off the
beat. It is for people and agents to write, and for a model to write from a recording, so everything in it is either
something that can be heard or can be left out.

```
resonant 2
set hihat pedal=0.85
bar 4/4 112 "groove"
kick X | ...7 | X.7. | .
snare . | X..g | .g | X+8
hihat Xx | Xx | Xx | Xx
bass E1! - . E1 | G1 . | A1 - . B1 | D2 .
bar "fill"
snare xxx | . | . | {3-28 X}
tom1 . | xxX | . | .
floor . | . | xxX | .
```

It plays wherever a score does: `resonant render song.txt`, `resonant-render song.txt out.wav`, and Python's
`Session().load_score('song.txt')`, which also takes the text itself. The page opens one too. `examples/song.txt` and
`examples/funk.txt` play the whole kit, `examples/piano.txt` is a piece for the piano, and eleven passages in different styles are in `examples/passages`.
Ten whole songs, from Bach to a tango, are in `examples/songs`, each written from an old edition. A JSON score
(`docs/headless.md`) has only times.

## Lines

| line | |
|---|---|
| `resonant 2` | the first line: the notation and its [version](#versions) |
| `start 0.42` | when the first bar begins, in seconds (0 if not given) |
| `seed 4` | for what the player scatters (where strokes land) |
| `set hihat pedal=0.85` | a piece's settings, or `master`'s `volume` (0 to 1): from the next bar on |
| `set room length=12 width=8` | the room the band plays in ([below](#the-room)): before the first bar |
| `bar 4/4 112 "verse" x2` | a bar: its metre, tempo and name, and how often it is played. The metre and tempo stay until changed |
| `snare . \| X \| . \| X` | what a piece plays in the bar |
| `also voice keys` | sounds in the bar that the kit has not: noted, not played |
| `# ...` | a comment |

- **A beat** is what the metre's lower number says, and the tempo counts those: a bar of 6/8 at 180 has six beats and
  lasts two seconds.
- **`|` goes between beats.** The steps in a beat divide it evenly, however many there are: `x` is a quarter note, `xxx` a
  triplet, `7 . . 5` two sixteenths. So a triplet can stand beside sixteenths, and a miscounted beat is an error that says
  which.
- **Louder and softer** are the strokes' own strengths: a crescendo is numbers that rise. There is no sign for it, as
  there is none for swing, so there is one way to write what is played.
- **A bar with its own tempo** is how time drifts: `bar 118.4`. **A pickup** is a short first bar.
- **A piece without a line** in a bar plays nothing there, and what rang on it stops at the bar.
- **Two lines for one piece** in a bar are two voices: a bass under a tune on the guitar.

The settings are how the instruments are set up, not what is played, so a transcription can leave them out.

## The room

Without one, each instrument is heard alone and up close. `set room` puts the band in a room, and you in it with them:

```
set room length=12 width=8 height=3.5 distance=1.5 walls=brick floor=audience ceiling=wood
```

| | | if not given |
|---|---|---|
| `length`, `width` | 2 to 60 metres. The band is at one end of its length | 6, 5 |
| `height` | 2 to 30 metres | 2.7 |
| `distance` | how far you are from the band: 0.3 to 30 metres (and a metre less than the length at most). The further, the more you hear the room and the less the instruments themselves | 1 |
| `walls`, `floor`, `ceiling` | `concrete`, `brick`, `plaster` (plasterboard), `wood` (boards), `glass`, `carpet`, `curtain` (heavy), `acoustic` (mineral wool) or `audience` (people in their seats) | `plaster`, `wood`, `acoustic` |

There is no setting for how much echo there is or how long it lasts: that follows from these, as in a real room. Big
and bare echoes for seconds, small and soft for a tenth of one. `distance` is how wet or dry it sounds.
How it is worked out is in [instruments.md](instruments.md#the-room).

## Steps

**On every line:**

| | |
|---|---|
| `.` | nothing: what rings is let go |
| `-` | what rings is held |
| `+9`, `-3` after a step | played 9 ms late, 3 ms early. After a `.`: let go late or early |
| `{3-28 X}` | things on one step: a flam (here), a drag, two strings plucked together |

**Drums and cymbals:**

| | |
|---|---|
| `1` to `9`, `X` | a stroke and how hard, in tenths; `X` is 10. `x` is 7, `g` (a ghost note) 3 |
| `X..g` | steps may be written without spaces when each is a single character |
| `5z` | the snare buzzed: the stick pressed into the head and left to bounce. A roll is buzzes in a row, 15 to 20 a second: `4z 4z 4z 4z`, or as hands play it, a few ms out and not all as hard: `4z+3 3z-5 4z 5z+2` |
| `6@side`, `X@rim`, `8@bell` | a stroke on a named spot: the snare's `side` (a side stick) and `rim`, the ride's `bell` |
| `7@0.3,-0.1` | a stroke on an exact spot: the centre is 0,0 and the rim 1 from it |
| `choke` | a crash or ride grabbed, until the next `.` |

**`pedal`, the hi-hat's:** `0` (open) to `100` (shut) moves it; `f` stamps it (the chick) and holds it down through `-`.

**Piano:** notes, A0 to C8, with how hard after a colon (`C4`, `C4:9`, `C4!`), and several at once in braces: `{C4 E4 G4:9}`. A note
rings through `-` until its key is let go. Two lines are two hands.

**`sustain`, `sostenuto` and `soft`, the piano's pedals:** `0` (up) to `100` (down), each on a line of its own. A pedal stays where it is
until it is moved, through `.` and from bar to bar. `sustain 100 | . | 0 100 | .` lifts it on the third beat and takes it again.

**Bass and guitar:**

| | |
|---|---|
| `E1`, `F#2`, `Bb1` | a note; C4 is middle C |
| `(0-2-2-0-0-0)`, `(Em)` | a chord strummed: its frets from the lowest string (`x`: not played), or its name |
| `u(Em)` | strummed upwards |
| `x`, `ux` | a scratch: the strings of the chord or note before it, muted |
| `E1:9`, `E1!` | how hard, 1 to 10; `!` is 10. Not given: 8 (a scratch: 7) |
| `hC4`, `/C4` | the string still ringing is hammered on (or pulled off) to C4, or slid there |
| `C4@G` | on the G string |
| `C4^1`, `-^2`, `-^0` | bent by semitones: as it starts, and while it is held |
| `C4~0.3`, `-~0.3` | vibrato and its depth in semitones |

The order after a note is velocity, string, bend, vibrato, milliseconds: `D4:9@G^1~0.2+12`.

## The standard spelling

The same music can be typed in many ways. `resonant notation song.txt` (Python: `standard_notation`) writes it in one:
bars written out, each beat in the fewest steps that hold it, strokes as digits, chords as frets, sharps, pieces in the
kit's order, and as few voices as the notes need. Writing the result again changes nothing, and it plays exactly the same
events. Comments are lost. A model should be trained on this spelling, and compared in it.

It keeps what the text claims: `7+40` on sixteenths and a stroke on a triplet may land at the same moment, but one is a late
sixteenth and the other a triplet, so they stay different.

## What a listener can't tell

| | |
|---|---|
| string and fret, exact spot | optional. Without one the engine picks, and the text doesn't claim to know |
| seed, settings, levels | in `set` and `seed` lines, apart from the notes |
| hammer-on or a soft pluck, an upstroke | write what is heard; not marked is the plain one |
| other instruments | `also`, with a word for each |

## From times to beats

A JSON score or a MIDI file says when things happen in seconds. `resonant notation score.json` (Python: `write_notation`)
writes it in bars:

- **The bars** are a MIDI file's own (its tempos and time signatures). For a score they are found from when things are
  played: `--tempo 96` and `--metre 3/4` say what is known. A found tempo is a guess, and can be twice or half what a person
  would count. On short grooves of kinds it was not fitted to, it was right about 70% of the time, and over 80% but for a
  factor of two; it looks only for 4/4 and 3/4.
- **The steps** of each beat are the coarsest that explain what is played in it, on every line together, and what is left is
  written as milliseconds. How loosely the players keep time is judged from the whole piece. Given the right bars, all of the example
  passages' notes come back on the step they were written on, and with 10 ms of random error on each, 98% do.
- **It plays the same** to the millisecond and to a tenth in strength. What the notation can't say (a finger resting on a
  drum, a piece's `physics`, grid size or backend) is left out with a warning, and a setting changed inside a bar moves to
  the nearest bar line.

## How close two transcriptions are

`resonant compare truth.txt guess.txt` (Python: `compare_scores`) says how far a guessed score is from the true one, from
0 (the same sounds) to 1 (nothing in common), and what went wrong:

```
distance 0.263 (0: the same, 1: nothing in common)
3 sounds found, 1 missed, 1 extra (within 50 ms)
  kick     found    2  missed    0  extra    0  off by 0.0 ms (0.0 late on average), strength by 0.00
  ...
  heard as something else: snare -> tom1, 1 time
```

It compares what is heard, not how it is written: strokes, the foot's chick, chokes, scratches, and notes (a chord is its
notes). Each sound is paired with one of the other score's if it is the same piece doing the same thing, begins within
50 ms (`--tolerance`) and, for a note, is within half a semitone where it starts. The pairing is the cheapest there is:

| | costs, as a share of a sound missed and another made up |
|---|---|
| time | up to 1/4, in proportion: at the tolerance |
| strength | up to 1/4: from silent to full |
| length (notes, chokes) | up to 1/4: 1 less the shorter over the longer. A piano's note lasts as long as its key or a pedal holds it |
| way of playing | up to 1/4: another spot; hammered, slid or plucked; how far the hi-hat's pedal is down; semitones bent apart |

- **Not compared**, since it can't be heard or isn't played: the string, an exact spot, an upstroke, settings and levels, `also`.
- **Not compared either: bars and beats.** Two texts that put the same sounds in different metres are at 0.
- The found, missed and extra counts are the usual precision and recall (`.precision`, `.recall`, `.f`), at the usual 50 ms.
- A recording's loudness says little about how hard each piece was struck, so a transcriber can be off in strength and right
  in all else: the figures for each piece show it apart.

## What it can't say yet

Found by writing the passages. The first three need work in the engine too.

- **A real choke.** `choke` rests one finger on the cymbal, which quietens a crash by about 7 dB in 0.3 s. A hand's grip stops it.
- **Brushes, mallets rolled on a cymbal, harmonics, a swell** on a note already ringing.
- **One finger's bend.** A bend moves every string of the instrument that rings, so a bent note over a held one can't be said.
- **The same note on two strings at once**, or two chords ringing over each other.
- **How fast a chord is strummed**, and a chord with some strings let go and others held.
- **A setting changed inside a bar.** It waits for the next.
- **Velocities finer than tenths**, and times finer than a millisecond.
- **Swing as a rule.** It is written as played, in triplets or milliseconds.

And by writing the songs (`examples/songs`). All of these can be written, but only the long way:

- **A section played again.** `x2` repeats one bar, so a strain that comes back is written out again. The songs play each strain once instead.
- **A note held into the next bar stays at its place among its piece's lines.** A bar with fewer voices keeps an empty line (`piano . | .`)
  to hold the place.
- **Grace notes, turns and rolls.** A grace note is a short step of its own before the beat, a turn is a triplet, and a snare roll is its strokes, each buzzed (`4z`) or, in an open roll, plain.
- **A note held for as long as the player likes, and slowing down.** Each is a new tempo on a bar.
- **Other chord names.** There is no `G7` or `Gm`: write the frets.

## Versions

- **2** has the room (`set room`).
- **1** had none. Its master had a `room`, 0 to 1, for a reverb effect that is no longer in the mix.

Version 1 still plays, its master's `room` left out with a warning; everything else in it means the same. What writes the
notation writes version 2. A JSON score has no version, and a master's `room` in one is a mistake.
