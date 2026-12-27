"""The two-head drums' fits: what is known of each drum, and the ranges the rest of its values can really have.

A range is worked out from the real thing before a search is let into it: the search will use any value it is given that
makes the numbers better, and one no drum has makes a drum no one has heard.
"""
from .fits import Fit, Stroke
from .search import Param

INCH = 0.0254
TURN = 6.2832


def heads(low_note: tuple[float, float], bottom: tuple[float, float], struck: tuple[float, float]) -> tuple[Param, ...]:
    """The two heads, the air and the mount. low_note, bottom: Hz in a vacuum, slack to tight; struck: kg/m2."""
    film = 'Mylar is 1390 kg/m3: '
    return (
        Param('fB', *low_note, 'the drum\'s tuning, slack to tight; the air on the head brings its note down from this'),
        Param('fR', *bottom, 'the bottom head: a fifth under the top to an octave over it'),
        Param('sigB', *struck, film + 'one 7.5 mil sheet to two of 7 mil with a coating'),
        Param('sigR', 0.1, 0.42, film + '3 mil (a snare\'s bottom head) to 12 mil'),
        Param('HB', 0.00018, 0.0005, 'how thick it is as it bends: one sheet, to two that slide on each other hardly at all'),
        Param('HR', 0.00007, 0.0003, '3 to 12 mil'),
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


def stick(radius: float) -> tuple[Param, ...]:
    return (
        Param('beatX', 0.03 * radius, 0.55 * radius, 'recorded as struck at the centre: within half way out'),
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


LOW_TOM = 7 * INCH
HIGH_TOM = 6 * INCH
SNARE = 7 * INCH

# settings: the controls nearest the recorded drum (its size, its note), where the search starts
DRUMS = {
    'low-tom': Fit(
        piece='floor', settings={'size': 14, 'tension': 0.68}, low=40, note=(75, 170),
        strokes=(Stroke('hard', ('low-tom-16', 'low-tom-14'), 1.0, 1.3), Stroke('soft', ('low-tom-5', 'low-tom-4'), 0.2, 1.3, 0.5)),
        held={'a': LOW_TOM},
        params=(Param('L', 10 * INCH, 14 * INCH, 'a 14 inch tom is 10 to 14 deep'), *heads((60, 180), (50, 300), (0.26, 0.6)), *stick(LOW_TOM), *over(LOW_TOM),
                Param('velocity:soft', 0.03, 0.5, 'a soft stroke against a hard one'))),
    'high-tom': Fit(
        piece='tom1', settings={'size': 12, 'tension': 0.91}, low=50, note=(120, 270),
        strokes=(Stroke('hard', ('high-tom-16', 'high-tom-15'), 1.0, 1.3), Stroke('soft', ('high-tom-5', 'high-tom-4'), 0.2, 1.3, 0.5)),
        held={'a': HIGH_TOM},
        params=(Param('L', 7 * INCH, 10 * INCH, 'a 12 inch tom is 7 to 10 deep'), *heads((80, 260), (65, 420), (0.26, 0.6)), *stick(HIGH_TOM), *over(HIGH_TOM),
                Param('velocity:soft', 0.03, 0.5, 'a soft stroke against a hard one'))),
    'snare-off': Fit(
        piece='snare', settings={'snares': 0}, low=100, note=(150, 340),
        strokes=(Stroke('hard', ('snare-off-12', 'snare-off-11'), 1.0, 0.8), Stroke('soft', ('snare-off-4', 'snare-off-3'), 0.2, 0.8, 0.5)),
        held={'a': SNARE},
        params=(Param('L', 3.5 * INCH, 8 * INCH, 'a 14 inch snare drum is 3.5 (a piccolo) to 8 deep'), *heads((150, 420), (150, 700), (0.26, 0.6)), *stick(SNARE), *over(SNARE),
                Param('velocity:soft', 0.03, 0.5, 'a soft stroke against a hard one'))),
}
