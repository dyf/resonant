# Songs from a seed

To learn to write down what it hears, a program needs many recordings with exactly what is played on each. This makes
them: any number of songs in the notation ([notation.md](notation.md)), their audio, and each piece on its own.

```sh
resonant songs -o songs --count 100 --audio --stems
```

```
songs/songs.jsonl        a line a song: its style, tempo, metre, key, form, pieces, length, and how loosely it is played
songs/000001.txt         the song in the notation, in its standard spelling
songs/000001.wav         what it sounds like
songs/000001/kick.wav    each piece alone, before its level and pan
```

A song is its seed and its number: the same two give the same text, whichever others are made. `--first 101` makes the
next ones. `--style blues` stays with one style, `--seconds 20-60` says about how long they are, and `--variety` prints
what they cover. From Python, `resonant.songs.song(seed, number)` gives a song's `text` and what it is `about`.

At full detail, 24 songs (583 s) took 473 s on all of a Ryzen 9 9900X. `--quick` renders on the grids the page
plays live, about four times as fast; the snare and the cymbals lose some of their highest sound.

## How a song is made

`python/resonant/library` has fourteen songs, written for this: rock, pop, funk, disco, blues, swing, bossa, reggae, a waltz, a 6/8 ballad,
metal, one in 7/8, hip hop and country. They are original (the public-domain songs in `examples/songs` are not among them), and each has a form, with an intro, sections that come back, and an end. They
play on their own too: `resonant render python/resonant/library/blues.txt`.

`python/resonant/songs.py` makes the others out of them. From the seed it chooses a song of the library, then changes:

- **the form**: which sections, in what order, how often, and whether they are cut short;
- **the key and the chords**: the whole song moved, and a section's bars moved by fourths, fifths and steps, as far as the necks go;
- **the drums**: another song's groove, strokes added and left out, ghost notes, a side stick, the hi-hat opened or played by the foot, and
  fills of their own, with flams and drags;
- **the bass and the guitar**: other strums, chords picked a note at a time, other notes of the line's own, hammer-ons, slides, bends, vibrato and octaves;
- **who plays**: now and then without the drums, the bass or the guitar, or one of them alone;
- **how it is played**: the tempo and how it drifts, how far each player is ahead or behind and how loosely, light swing, accents, and dynamics: sections
  softer and louder, crescendos and fades;
- **the sound**: each instrument's controls, within what real ones are set to, the microphones, the room, and each piece's level and pan.

All of it is in the text: timing as milliseconds, and strength as tenths. The engine reads the notation, so nothing is played that the text doesn't say.

A language model wrote the library and could write more of it: a new file there is a new style (one whose beats
are in three is named in `TRIPLETS` too). It doesn't write each song,
because a program is faster, gives the same song for the same seed, and doesn't fall back on the same few ideas.

## How varied they are

`--variety`, for songs 1 to 200 of seed 1:

| | |
|---|---|
| styles | rock 20, seven 20, swing 20, disco 17, pop 16, funk 15, bossa 14, country 14, blues 13, reggae 13, hiphop 11, waltz 11, metal 10, ballad 6 |
| on another style's drums | 56 |
| metres | 4/4 182, 7/8 20, 3/4 11, 6/8 6 |
| tempos | 63 to 298, half under 128.5 |
| seconds | 14.93 to 75.56, half under 40.42 |
| pieces | kick 191, snare 191, hihat 187, bass 179, guitar 176, crash 175, tom1 140, floor 110, ride 109, tom2 87 |
| songs with | ghost notes 169, flams and drags 65, side stick 69, rim shot 11, ride bell 20, choke 8, hi-hat foot 72, hi-hat pedal moved 120, chords 171, upstrokes 91, scratches 37, hammered or slid 128, bends 15, vibrato 59, triplets 132, two guitar voices 9, a crescendo or a fade 147 |
| like the song most like it | 0.07 to 0.83, half under 0.56 (1: the same) |

How alike two songs are (`songs.alike`) is measured bar by bar, each against the most similar bar of the other song: what both play
over what either plays, whatever the tempo, timing and strengths. The songs of the library are at most 0.39 alike.

The songs are only as varied as the library: it has no piano, no brushes, no 5/4 and no second guitar, and the harmony is simple. More songs in it help more than more songs made
from it.
