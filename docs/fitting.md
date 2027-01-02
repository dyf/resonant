# Fitting an instrument to a recording

`fit/` searches an instrument's physical values for those that sound most like recorded strokes of a real one. The
sound still comes only from the simulation: a fit chooses a head's weight or a stick's speed, never a filter or a tone.

```
npm install && npm run build && npm run runtime     # the engine and its Python module (docs/development.md)
$env:PYTHONPATH = 'build-native/python'             # PowerShell; export PYTHONPATH=build-native/python elsewhere
uv run python -m fit list                           # the fits there are
uv run python -m fit fetch low-tom                  # download its recordings
uv run python -m fit run low-tom                    # fit it, and write fits/low-tom/report.md
```

A run has a number of tries (`--tries`) and a seed (`--seed`), never a time limit, so the same command finds the same
values again, on any number of processes (`--workers`). NumPy is all it needs. `--only fB,mount` searches for those values and
leaves the rest as they are: what puts an instrument in tune without touching a brightness that was right.
The crash's and the ride's strokes are played on two of the page's live grids as well (`live`, `coarse`): a ride fitted on the fine grid alone was the
better for it offline, and rang as bare tones live. The loss hardly heard that, so a cymbal's now counts how much less noisy
it rings on than the recording (`wash`). The hi-hat's are played on its live grid too (`live`, `live-closed`). `--start
fits/snare/values.json` goes on from another run's, and `--full` searches on the fine grid that is heard (the hi-hat's
2200 tries take about 40 minutes).

`--strokes open` fits those strokes alone: whether the instrument can play them at all, or the others hold it back. And
`python -m fit grids hihat --values fits/hihat/values.json --on cpu:128,gpu:72` plays each stroke on those engines and grids,
as it is now and with those values, and writes the loss's parts, clips and pictures beside the recording's. Clips to
listen to are made so: a script of their own has once played the open hi-hat with its pedal in another place than the recorded one's.

`python -m fit vary hihat --strokes open` moves each value on its own, down and up by a tenth of its range (`--by`), and
says what that does to each part of the loss: which of them the shimmer hangs on, or the pitch.

`--wide 12` is for a fit that one search gets stuck in: 12 searches (`--tries` each) from all over the ranges, on a rough grid
(the hi-hat's is its live one, 72 cells), then the best few places of each played in full, and the best three of all searched
on from there (`--polish` tries each). They are written as `finalist-1` to `3`, for `grids --values` to play. Of 44 cymbals
made at random, the rough grid put the full strokes in much the same order as the fine one (a rank correlation of 0.90) in a
seventh of the time. A tap was no cheaper, and said next to nothing of the full stroke's pitch.

The hi-hat's tries are judged on six strokes that differ by a few hundredths in how hard and how far out they land (`HITS`), and
its report on ten others (`OTHERS`). Judged on one, every fit was the better for that very stroke: a pitch 0.15 semitones off
was 0.70 off on the others, and a listener heard it as high. In a search, a cymbal's term past what `PASS` allows
costs more than its share of the loss (`FAULT`), or a hi-hat's pitch was given up for a little more of all the rest.

`--notes` tunes a cymbal by its shape and metal alone, on a tap that rings clean, before the rest is fitted. Under a full
stroke the metal stretches and its notes move and spread, so that a change of 2 % in its stiffness makes how well they match
jump about: 2800 tries found nothing.

There is a fit for every instrument in the kit: `kick`, `low-tom`, `high-tom`, `snare` (and `snare-off`, with its wires
off, `snare-buzz`, its stick left to bounce, and `snare-hiss`, its wires and the floor alone), `bass`, `guitar`, `crash`, `ride`, `hihat` and `piano`. The values that ship were found by earlier scripts, with the same
recordings, and judged by ear; these fits repeat that in the open.

- The kick's hears only the microphone inside it: the recording's other one is a loudspeaker's cone, with a resonance
  of its own.
- The strings' are recorded straight from the pickups, so ours are played without an amp (`direct`).
- The hi-hat's is one hat, open, half open, closed, and shut by the foot. Its search runs on a coarser grid than its
  report, which plays the grid offline renders do.

- The piano's is one piano for nine notes, soft and hard, and three keys let go. Its strings' pitches, lengths and weights are not
  searched for: `fit/piano_wires.py` works them out from the pitch and the stretch of 30 recorded notes (`fetch wires`). It
  hears the recording's two microphones as one.

Tries take from a tenth of a second of one core (a note) to twenty seconds (the hi-hat's four strokes). On 20 cores
8000 tries of the bass take about a quarter of an hour, 3000 of the crash or the ride about 40 minutes, and 2500 of the
hi-hat about three quarters of an hour.

## What comes out

In `fits/<name>/`:

- `report.md`: each value now and fitted, with its range and why it has that range; for each stroke the loss's parts,
  the note, and each octave's level and decay, beside the recording's and another real take's.
- `<name>-<stroke>.png`: spectrograms of the recording, ours now, and ours fitted.
- `<name>-<stroke>-REAL.wav`, `-NOW.wav`, `-OURS.wav`: clips to listen to, equally loud, each stroke twice.
- `values.json`: the values, as a `physics` setting; the recordings (each with its checksum), the seed, the number of
  tries, and the commit it ran at. Keep this with any value that becomes a default, so it can be traced and run again.

Nothing in the kit changes by itself. Look at the pictures, then listen, before a value becomes a default.

## Physical values by name

Every piece of the kit takes its physical values directly, over what its controls make of them:

```python
import resonant
resonant.physics('snare')['fB']      # {'value': ..., 'unit': 'Hz', 'min': 10, 'max': 1000, 'about': ...}
s = resonant.Session()
s.add('snare', physics={'fB': 255, 'mount': [0, 4, 3]})
s.add('bass', physics={'direct': 1, 'handAt': 0.12})   # no amp, plucked 12 cm from the bridge
```

They work in a score too (`"physics": {"fB": 255}` among a piece's settings, or in a `set` event), on the CPU and the
GPU. `min` and `max` are what the engine takes, far wider than real instruments.
Only the experimental `drum` has none.

## Adding a fit

A fit is an entry in `fit/drums.py`, `fit/strings.py` or `fit/cymbals.py`: the piece, its strokes, and the values to
search. A value is one of the piece's physical values, `neckHz.1` for the second of a list, or a control. With a
stroke's name after it, it is that stroke's alone: `velocity:soft`, `handAt:E-f`, `pedal:closed`.

1. **Recordings.** Add them to `fit/recordings.json`: the repository, commit and path they come from, git's checksum,
   and the source's licence. Two takes of each stroke or more: tones that stand out in one take are not all there in the
   next. They are downloaded to `recordings/` (or `$RESONANT_RECORDINGS`), never committed.
2. **Ranges.** Work out from the real instrument what each value can be, and write down why. The search takes whatever
   makes its number better, so a range that lets in a drum no one could build ends in one. The report names every value
   that ends at the end of its range: such a fit is telling you the range, the physics or the recording is wrong.
3. **Several strokes, one set of values.** Hard and soft at least. Values that fit one stroke alone are often wrong.
4. **`low`**, the lowest pitch compared, under the instrument's lowest note. Otherwise a missing low end is not seen.
5. **`note`**, where the instrument's note is, so that it is compared on its own: the loss alone let a snare drum's fall
   a semitone and a half to better the rest.
6. **`heard`**, no longer than the recording is clean for.

## The loss

`fit/loss.py` says how far a sound is from a recording in one number, from seventeen parts: the whole spectrogram, the
balance of third octaves over time, how far tones stand out, how the level wavers, whether tones stay in place, where
the body's tones lie, lone tones that shouldn't be there, how strong the sound is at each quarter tone (so that a tone at the
wrong pitch counts twice: where it is and where it should be), and, for strings, how fast the note fades, at first and
then on. (A tone more than 25 dB over what is round it counts as alone: how much more
depends on the recorder's noise.) Each stroke's loudness is left out of these; how much
louder a hard stroke is than a soft one is compared separately, and so is the note, where a fit names one: two points a
semitone (at half a point, the snare's hard stroke stayed 40 cents flat to better the rest).

A recording doesn't end in silence: there is the room, and the rest of the kit ringing along. So what it holds once its
stroke is over is laid under ours too before they are compared; without it, fits made drums ring on to fill the noise. And the notes
of the kit's other drums (a fit's `others`) are cut out of both: what looked like the snare's second tone, 181 Hz, is the high tom.

The recordings of the toms and the snare were made in a room, and ours are dry. The room is in the recordings' tails: from 0.25 to
0.55 s, over 1.4 kHz, every stroke of theirs dies away at much the same rate (60 dB in 0.7 to 0.95 s), some 13 to 16 dB under the
stroke, hard or soft, toms or snare, its wires on or off. So a fit has a `room` (`fit/drums.py`), and ours are heard in it before they
are compared, and in the report's clips and pictures. The snare's note has such a tail as well: it falls 60 dB in 0.21 s to begin with, as ours
does, then something at 220 Hz goes on, whatever the note was (226 Hz with the wires off, 234 with them on), and after the toms too. Measured from the toms alone, it also explained most of what the snare seemed
to lack there. It is how they were recorded, not part of the instrument: nothing of it is in the kit.
For the drums the balance of the thirds counts double, or a kick is fitted by giving up its click.

It was tested on a listener's judgements of 54 pairs of clips (`uv run python -m fit verdicts`; the clips are not in the
repository). It agrees with 51:

| | agrees |
| --- | --- |
| open hi-hat | 23 of 24 |
| crash | 4 of 4 |
| ride | 2 of 2 |
| high tom | 2 of 3 |
| low tom | 4 of 4 |
| snare, hard and soft | 16 of 16 |
| kick | 0 of 1 |

It also puts the bass's clips in the order the listener did, and its largest error on the string they said was wrong. Its
weights were chosen on those same judgements, so this shows it can agree with a listener, not that it will on a new
sound. Run it after any change to the loss: several that seemed plain improvements agreed with fewer. How fast a sound
fades was one of those: counted for the drums it agreed with as few as 32, so it counts for strings alone, whose first
fits without it died away nearly twice too fast.

A cymbal is the other exception, for its top (`shimmer`: 1.5 to 6, 12 and 18 kHz, from 0.3 s on). The open hi-hat's top died
twice too fast through fit after fit, because the loss put one that rang on as the real one's does further off (3.6 against
3.4). With it counted, and where the tones lie counted for more, those two change places and the verdicts agree as before.
Its loudest tones from 700 Hz to 2 kHz, where the ear finds its pitch, have to lie where the recording's do (`pitch`, in
semitones). Two open hi-hats that `chord` told apart were heard at one pitch, too high in both.
How loud its single tones ring on counts as well (`ring`): the next fit had the pitch, and rang over its own shimmer. Its tones are compared with the recording's pitch by pitch too (`chord`): one whose tones lay 1.6 semitones high from 800 Hz to
2 kHz passed for in tune, as `main` takes them on average.

Three more came of the ride, each from a clip a listener turned down while the loss was content:

- `centre`, where the middle of its ring lies up to 5 kHz: the tone under its shimmer was too low, and `pitch` stops at 2 kHz.
- `tuned`, how many semitones all its notes lie off together: the next had louder high tones, which met `centre`, and notes still 2 semitones flat.
- `top`, how loud its shimmer is against the rest: the next was in tune, its shimmer 5 to 8 dB too loud. `shimmer` hears only how fast it dies.

And one of a crash, before anyone had to hear it: `hit`, how much louder than the recording's everything over 8 kHz is in the first 0.1 s.
A fit that had its ring right at last struck it with so hard a stick that each stroke began with a click, 11 dB too much up there, and `top`
listens only after that. A duller hit than the recording's doesn't count: of two rides the listener liked the duller.

They count for little in the sum, or they would lose older verdicts. But in a search, whatever is past what passes (below) costs
extra, so a fit can't buy a better sum with it.

A better score than before is not yet a good sound. So a cymbal's report begins with whether each stroke's shimmer, tones and
wash are near enough the recording's (`PASS` in `fit/loss.py`), and says it is not ready to be heard where one is not.

A piano has a score of its own (`fit/keys.py`): the loss, and with it what a listener heard wrong while the loss was content.
These are the wash between a note's tones, each overtone's level and pitch, how loud the notes are against one another as
they ring, and how a key let go dies away. On the seven sets of clips that were listened to as it was built, it falls from 25 to 11, then 8, as they
were judged better. It doesn't tell the last two apart (8.0 and 8.4, the one approved): they differ in their dampers, which those clips
don't play. These parts count for the piano alone.
