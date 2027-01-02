"""The two-head drums' fits: what is known of each drum, and the ranges the rest of its values can really have.

A range is worked out from the real thing before a search is let into it: the search will use any value it is given that
makes the numbers better, and one no drum has makes a drum no one has heard.
"""
from .fits import Fit, Stroke
from .loss import BALANCE
from .search import Param

INCH = 0.0254
TURN = 6.2832
TOMS = (113.0, 180.0, 286.0, 547.0, 681.0, 993.0)   # Hz: the recorded kit's own toms, which ring along with its snare
# the room over the toms and the snare (Hz, dB, s), from the recordings alone: from 0.25 to 0.55 s every stroke of theirs, hard or soft,
# wires on or off, dies away at much the same rate, as far under its own beginning. Under 1.4 kHz the toms outlast it, and it is from the
# snare with its wires off: the tail of its note (226 Hz; 234 with them on) is at 220 Hz either way, and after both toms too
ROOM = ((230.0, -20.0, 0.9), (500.0, -30.0, 0.6), (1000.0, -19.0, 0.9), (1400.0, -15.0, 0.95), (2800.0, -16.0, 0.82), (5600.0, -13.0, 0.75), (8000.0, -13.0, 0.7), (11300.0, -24.0, 0.8))
NAKED_DRUMS = (127.0, 151.0, 179.0, 196.0)          # the other kit's, with its kick: as loud at 0.5 s as at 0.3


def heads(low_note: tuple[float, float], bottom: tuple[float, float], struck: tuple[float, float], snare: bool = False) -> tuple[Param, ...]:
    """The two heads, the air and the mount. low_note, bottom: Hz in a vacuum, slack to tight; struck: kg/m2."""
    film = 'Mylar is 1390 kg/m3: '
    return (
        Param('fB', *low_note, 'the drum\'s tuning, slack to tight; the air on the head brings its note down from this'),
        Param('fR', *bottom, 'the bottom head: a fifth under the top to an octave over it'),
        Param('sigB', *struck, film + 'one 7.5 mil sheet to two of 7 mil with a coating'),
        Param('sigR', 0.07, 0.18, film + '2 to 5 mil, as a snare\'s bottom heads are') if snare else Param('sigR', 0.1, 0.42, film + '3 to 12 mil'),
        Param('HB', 0.00018, 0.0005, 'how thick it is as it bends: one sheet, to two that slide on each other hardly at all'),
        Param('HR', 0.00005, 0.000127, '2 to 5 mil') if snare else Param('HR', 0.00007, 0.0003, '3 to 12 mil'),
        Param('lugSpread', 0.0, 0.3, 'a drum tuned by ear: lugs within a semitone or two of each other', log=False),
        Param('lugTurn', 0.0, TURN, 'any way round', log=False, around=True),
        Param('t60', 1.0, 20.0, 'the plastic\'s own loss at the bottom, without the air\'s and the mount\'s'),
        Param('hfDb', 20.0, 400.0, 'Mylar\'s loss factor, 0.005 to 0.02 and more with a coating'),
        Param('hfLevel', 200.0, 6000.0, 'the loss peak of the film'),
        Param('friction', 1e-6, 1e-2, 'the same loss as the head stretches, over the first tens of ms'),
        Param('mount.0', 0.02, 40.0, 'a drum on a stand bounces: a ring of half a second at the shortest'),
        Param('mount.1', 0.02, 40.0, 'and rocks'),
        Param('mount.2', 0.02, 40.0, 'the other way'),
    )


def stick() -> tuple[Param, ...]:   # (it lands where the kit's strokes do: `at` in src/core/kit.js)
    return (
        Param('beatRad', 0.003, 0.016, 'a stick\'s tip, and what it presses the head round it into'),
        Param('beaterMass', 0.008, 0.035, 'a 50 to 60 g stick held in the fingers: a third to a half of it acts, less with its bend'),
        Param('hitK', 1e7, 1e11, 'a wood or nylon tip on film'),
        Param('hitP', 1.5, 2.6, 'a ball on a flat is 1.5; a tip sinking into a film more', log=False),
        Param('hitLoss', 0.01, 0.4, 'a stick bounces back at a half to nine tenths of its speed'),
        Param('speed', 5.0, 16.0, 'a hard stroke, filmed'),
    )


def over(radius: float) -> tuple[Param, ...]:
    """the microphone over the kit"""
    return (
        Param('topMic.0', 0.1 / radius, 0.8 / radius, '0.1 to 0.8 m to one side (in radii of the head)'),
        Param('topMic.1', 0.3, 1.2, '0.3 to 1.2 m over the head'),
        Param('topMic.2', 0.0, TURN, 'any way round', log=False, around=True),
    )


def wires() -> tuple[Param, ...]:
    """the snare wires, and the floor their sound comes back off (they lie under the drum)"""
    return (
        Param('wires.0', 0.006, 0.035, '20 coils of steel wire, 10 to 30 g with their share of the plates'),
        Param('wires.1', 15.0, 400.0, 'loose to tight: a coil that sags, to one pulled as far as a strainer goes'),
        Param('wires.2', 0.00002, 0.004, 'the strainer pulls them past the head by up to a few mm'),
        Param('wires.3', 1e3, 1e6, 'a coil pressing on thin film'),
        Param('wires.4', 1e-7, 1e-4, 'what that touch loses: hardly any, to most of it'),
        Param('wires.5', 0.5, 300.0, 'a wire rings for seconds at the longest, in the air and at its plates'),
        Param('wires.6', 1e-6, 0.03, 'a coil\'s turns rub as it bends'),
        Param('wires.7', 0.02, 0.6, 'no two are pulled alike'),
        Param('wires.8', 0.24, 0.32, 'plate to plate, under a 14 inch drum'),
        Param('floor.0', 0.3, 1.0, 'how far a snare stand holds it off the floor'),
        Param('floor.1', 0.1, 1.0, 'a carpet to bare boards', log=False),
    )


def pedal_drum() -> tuple[Param, ...]:
    """a bass drum with a pillow in it, its pedal, and the microphone inside"""
    film = 'Mylar is 1390 kg/m3: '
    return (
        Param('a', 10 * INCH, 12 * INCH, 'a 20 to 24 inch drum'),
        Param('L', 0.3, 0.5, '12 to 20 deep'),
        Param('fB', 40.0, 190.0, 'the struck head, slack to tight, in a vacuum; the air on it brings that down by half and more'),
        Param('fR', 40.0, 300.0, 'the front head: a fifth under it to an octave over it'),
        Param('sigB', 0.3, 0.9, film + '8 mil to two of 10 mil with a patch'),
        Param('sigR', 0.22, 0.5, film + '6 to 14 mil'),
        Param('HB', 0.00018, 0.0005, 'one sheet, to two that slide on each other hardly at all'),
        Param('HR', 0.00018, 0.00035, '7 to 14 mil'),
        Param('lugSpread', 0.0, 0.3, 'a drum tuned by ear', log=False),
        Param('lugTurn', 0.0, TURN, 'any way round', log=False, around=True),
        Param('t60', 0.1, 6.0, 'the struck head with a pillow against it, to one without'),
        Param('t60R', 0.1, 6.0, 'the front head, the same'),
        Param('hfDb', 20.0, 900.0, 'Mylar\'s loss factor, 0.005 to 0.02, and the pillow\'s on it'),
        Param('hfLevel', 200.0, 6000.0, 'the loss peak of the film'),
        Param('friction', 1e-6, 1e-2, 'the same loss as the head stretches'),
        Param('mount.0', 0.05, 200.0, 'it stands on spurs and a pedal: bouncing'),
        Param('mount.1', 0.05, 100.0, 'rocking'),
        Param('mount.2', 0.05, 100.0, 'the other way'),
        Param('airLoss.0', 0.5, 3000.0, 'an empty shell, to one with a pillow in it'),
        Param('airLoss.1', 1.0, 3000.0, 'the same at 1 kHz'),
        Param('pillow.0', 0.5, 400.0, 'what the pillow drags on the struck head'),
        Param('pillow.1', 0.5, 400.0, 'and on the front one'),
        Param('pillow.2', 30.0, 2000.0, 'the pillow\'s own rate: above it, it is left behind'),
        Param('portLoss', 5.0, 400.0, 'air pushed through a hole'),
        Param('beatRad', 0.008, 0.03, 'a beater\'s face where it meets the head'),
        Param('beaterMass', 0.04, 0.3, 'a beater of 80 to 120 g and its shaft, less or more as the pedal and the foot go with it'),
        Param('hitK', 1e6, 3e9, 'felt to plastic'),
        Param('hitP', 1.5, 2.6, 'a ball on a flat is 1.5; felt more', log=False),
        Param('hitLoss', 0.002, 1.0, 'plastic to felt'),
        Param('foot', 1.0, 300.0, 'a foot resting on the pedal, to one leaning on it'),
        Param('leg', 0.3, 300.0, 'how the leg gives'),
        Param('back', 0.003, 0.15, 'the beater caught almost on the head, to most of its way back'),
        Param('speed', 1.5, 9.0, 'a pedal\'s beater'),
        Param('topMic.0', 0.05, 0.8, 'inside the shell (in radii of the head)'),
        Param('topMic.1', 0.03, 0.32, 'and inside its depth'),
        Param('topMic.2', 0.0, TURN, 'any way round', log=False, around=True),
        Param('micCut', 8.0, 45.0, 'where a bass drum microphone\'s low end gives out'),
    )


LOW_TOM = 7 * INCH
HIGH_TOM = 6 * INCH
SNARE = 7 * INCH

HISS = ('floor.1', *(f'wires.{i}' for i in range(8)))   # not the heads, which are the same with the wires off, nor how long the wires are

# settings: the controls nearest the recorded drum (its size, its note), where the search starts
DRUMS = {
    'low-tom': Fit(
        piece='floor', balance=BALANCE, settings={'size': 14, 'tension': 0.68}, room=ROOM, low=40, note=(75, 170),
        strokes=(Stroke('hard', ('low-tom-16', 'low-tom-14'), 1.0, 1.3), Stroke('soft', ('low-tom-5', 'low-tom-4'), 0.2, 1.3, 0.5)),
        held={'a': LOW_TOM},
        params=(Param('L', 10 * INCH, 14 * INCH, 'a 14 inch tom is 10 to 14 deep'), *heads((60, 180), (50, 300), (0.26, 0.6)), *stick(), *over(LOW_TOM),
                Param('velocity:soft', 0.03, 0.5, 'a soft stroke against a hard one'))),
    'high-tom': Fit(
        piece='tom1', balance=BALANCE, settings={'size': 12, 'tension': 0.91}, room=ROOM, low=50, note=(120, 270),
        strokes=(Stroke('hard', ('high-tom-16', 'high-tom-15'), 1.0, 1.3), Stroke('soft', ('high-tom-5', 'high-tom-4'), 0.2, 1.3, 0.5)),
        held={'a': HIGH_TOM},
        params=(Param('L', 7 * INCH, 10 * INCH, 'a 12 inch tom is 7 to 10 deep'), *heads((80, 260), (65, 420), (0.26, 0.6)), *stick(), *over(HIGH_TOM),
                Param('velocity:soft', 0.03, 0.5, 'a soft stroke against a hard one'))),
    'snare-off': Fit(
        piece='snare', balance=BALANCE, settings={'snares': 0}, room=ROOM, low=100, note=(195, 340), others=TOMS,
        strokes=(Stroke('hard', ('snare-off-12', 'snare-off-11'), 1.0, 0.8), Stroke('soft', ('snare-off-4', 'snare-off-3'), 0.2, 0.8, 0.5)),
        params=(Param('a', 0.168, 0.178, 'a 14 inch drum: its head bends from a little inside the edge'), Param('L', 3.5 * INCH, 8 * INCH, 'a 14 inch snare drum is 3.5 (a piccolo) to 8 deep'), *heads((150, 420), (150, 700), (0.26, 0.6), snare=True), *stick(), *over(SNARE),
                Param('velocity:soft', 0.03, 0.5, 'a soft stroke against a hard one'))),
    # one drum, its wires on and thrown off, struck and rolled
    'snare': Fit(
        piece='snare', balance=BALANCE, room=ROOM, low=100, note=(195, 340), others=TOMS,
        strokes=(Stroke('hard', ('snare-36', 'snare-34'), 1.0, 0.8), Stroke('soft', ('snare-12', 'snare-10'), 0.2, 0.8, 0.5),
                 Stroke('hard-off', ('snare-off-12', 'snare-off-11'), 1.0, 0.8, 0.4, {'snares': 0}), Stroke('soft-off', ('snare-off-4', 'snare-off-3'), 0.2, 0.8, 0.2, {'snares': 0}),
                 Stroke('buzz', ('snare-buzz-9', 'snare-buzz-8'), 0.4, 0.8, 0.5, gesture='buzz'), Stroke('soft-buzz', ('snare-buzz-5', 'snare-buzz-4'), 0.12, 0.8, 0.3, gesture='buzz')),   # (the hand that lets it bounce is fitted by snare-buzz)
        params=(Param('a', 0.168, 0.178, 'a 14 inch drum: its head bends from a little inside the edge'), Param('L', 3.5 * INCH, 8 * INCH, 'a 14 inch snare drum is 3.5 (a piccolo) to 8 deep'), *heads((150, 420), (150, 700), (0.26, 0.6), snare=True), *stick(), *over(SNARE), *wires(),
                Param('velocity:soft', 0.03, 0.5, 'a soft stroke against a hard one'), Param('velocity:hard-off', 0.4, 1.0, 'another hard stroke'), Param('velocity:soft-off', 0.03, 0.5, 'another soft one'))),
    # the same drum, the stick pressed into it and left to bounce: only the hand is searched for
    'snare-buzz': Fit(
        piece='snare', balance=BALANCE, room=ROOM, low=100, note=(195, 340), others=TOMS,
        strokes=(Stroke('hard', ('snare-buzz-12', 'snare-buzz-11'), 1.0, 0.8, gesture='buzz'), Stroke('medium', ('snare-buzz-9', 'snare-buzz-8'), 0.4, 0.8, gesture='buzz'),
                 Stroke('soft', ('snare-buzz-5', 'snare-buzz-4'), 0.12, 0.8, gesture='buzz')),
        params=(Param('buzz.0', 0.3, 1.0, 'a full buzz is thrown a little slower than a full stroke'),
                Param('buzz.1', 5, 300, 'the fingers hold the stick as a spring, so that it bounces 7 to 50 times a second'),
                Param('buzz.2', 0.0005, 0.1, 'how the hand gives as the stick moves: hardly at all, to one that stops it in a few bounces'),
                *(Param(f'velocity:{n}', lo, hi, 'how hard, of a full one') for n, lo, hi in (('medium', .2, .8), ('soft', .04, .4))))),
    # the hiss of its wires, on strokes and buzzes alike: the wires and the floor alone, the heads as they are
    'snare-hiss': Fit(
        piece='snare', balance=BALANCE, room=ROOM, low=100, note=(195, 340), others=TOMS,
        strokes=(Stroke('hard', ('snare-36', 'snare-34'), 1.0, 0.8), Stroke('soft', ('snare-12', 'snare-10'), 0.2, 0.8),
                 Stroke('buzz', ('snare-buzz-9', 'snare-buzz-8'), 0.4, 0.8, gesture='buzz'), Stroke('soft-buzz', ('snare-buzz-5', 'snare-buzz-4'), 0.12, 0.8, gesture='buzz'),
                 Stroke('hard-off', ('snare-off-12', 'snare-off-11'), 1.0, 0.8, 0.4, {'snares': 0})),
        params=tuple(q for q in wires() if q.id in HISS)),
    # no note: it glides, and two strokes of the real one differ by four semitones by that measure
    'kick': Fit(
        piece='kick', balance=BALANCE, low=20,   # (compared from 28, a fit hummed at 24)
        others=NAKED_DRUMS,
        strokes=(Stroke('hard', ('naked-kick-in-v5', 'naked-kick-in-v4'), 1.0, 0.6), Stroke('medium', ('naked-kick-in-v4', 'naked-kick-in-v5'), 0.8, 0.6, 0.7)),
        params=(*pedal_drum(), Param('velocity:medium', 0.4, 1.0, 'a hard stroke, but not the hardest'))),
}
