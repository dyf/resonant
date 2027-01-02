"""The grand piano's fit: nine notes across the keyboard, soft and hard, two more hard, sixteen of middling strength, most on keys between those,
and three keys let go; one piano for all of them.

Its strings' pitches, lengths and weights are not searched for: piano_wires.py works them out from the recordings.
"""
import json

from .fits import Fit, Stroke
from .loss import RING
from .piano_wires import MEASURED
from .search import Param

# MIDI note, and as recorded: the pitch (Hz) and how far a stiff string stretches its overtones (B)
NOTES = {'A0': (21, 27.1157, 2.5141e-4), 'C2': (36, 65.0229, 9.6012e-5), 'D#3': (51, 155.346, 1.2568e-4), 'C4': (60, 261.418, 2.9374e-4), 'A4': (69, 440.090, 6.4663e-4),
         'F#5': (78, 741.200, 1.4217e-3), 'D#6': (87, 1249.35, 3.0729e-3), 'C7': (96, 2116.04, 5.2951e-3), 'F#7': (102, 2982.42, 1.2277e-2)}
BETWEEN = ('F#1', 'A1', 'D#2', 'F#2', 'A2', 'C3', 'F#3', 'A3', 'F#4', 'C5', 'A5', 'C6', 'A6')
NOTES |= {k: (r['midi'], r['hz'], r['B']) for k, r in json.loads(MEASURED.read_text(encoding='utf-8')).items() if k in BETWEEN}
ENDS = tuple(k for k in NOTES if k not in BETWEEN)
ROOM = dict(length=7, width=5, height=2.8, distance=.3, floor='carpet', walls='plaster', ceiling='plaster')   # a room's, its microphones close: of eighteen tried, one of the two nearest
HOW = {'soft': (4, 0.318), 'mid': (10, 0.5), 'hard': (16, 1.0)}   # the recording's layer, of 16; how hard, against a hard one


def struck(name: str, how: str) -> Stroke:
    midi, *tuned = NOTES[name]
    return Stroke(f'{name}-{how}', (f'piano-{name}-v{HOW[how][0]}',), HOW[how][1], note=midi, tuned=tuple(tuned),
                  low=min(max(.8 * tuned[0], 40.0), 400.0), like=how)


def released(name: str) -> Stroke:
    midi, *tuned = NOTES[name]
    return Stroke(f'{name}-let-go', (f'piano-{name}-let-go', f'piano-{name}-v13'), 1.0, .7, note=midi, tuned=tuple(tuned), gesture='release', low=max(.8 * tuned[0], 40.0))


def along(name: str, *ranges: tuple[float, float, str], log: bool = True) -> tuple[Param, ...]:
    """a value at the lowest key, at middle C and at the highest"""
    return tuple(Param(f'{name}.{i}', a, b, why, log=log) for i, (a, b, why) in enumerate(ranges))


def places(name: str, *ranges: tuple[float, float]) -> tuple[Param, ...]:
    return tuple(Param(f'{name}.{i}', a, b, 'a bridge\'s place on such a board', log=False) for i, (a, b) in enumerate(ranges))


PIANO = {'piano': Fit(
    piece='piano', room=ROOM, fade=RING, placed=0, judge='keys',
    strokes=(*(struck(n, how) for n in ENDS for how in ('soft', 'hard')), *(struck(n, 'hard') for n in ('A5', 'C6')), *(struck(n, 'mid') for n in (*BETWEEN, 'C2', 'C4', 'A4')), *(released(n) for n in ('D#3', 'C4', 'D#6'))),
    quiet=('piano-F#7-v16', 'piano-C7-v16', 'piano-C7-v4', 'piano-F#7-v4'),
    params=(
        Param('spread', 0.1, 2.0, 'what a tuner leaves between a key\'s strings'),
        Param('loss', 0.001, 0.15, 'the strings\' ends'),
        Param('ends', 1e-4, 0.1, 'steel rubbing on its bridge pins and its bar'),
        Param('bendLoss', 1e-4, 4e-3, 'steel where it bends'),
        Param('stringQ', 3e3, 5e4, 'steel wire'),
        Param('copper', 1.0, 8.0, 'copper rubbing on steel'),
        Param('split', 1e-5, 2e-3, 'up and down against sideways'),
        Param('lean', 0.01, 0.6, 'the bridge gives less sideways'),
        Param('lever', 0.001, 0.6, 'the lengthwise pull rocks a bridge 3 cm high'),
        Param('longQ', 30.0, 1500.0, 'steel, held by wood'),
        Param('behind', 0.1, 1.6, 'the lengths behind the bridge'),
        Param('behindLoss', 0.5, 40.0, 'short lengths, some of them felted'),
        *along('hammerKg', (9.5e-3, 13e-3, 'bass hammers weigh 10 to 12 g'), (7.5e-3, 10.5e-3, 'middle ones 8 to 10'), (4e-3, 7.5e-3, 'the top ones 4 to 7')),
        *along('felt', (0.5, 20.0, '3 N measured at C2'), (1.0, 35.0, '7 N at C4'), (10.0, 400.0, '27 N at C7, and harder at the end')),
        *along('feltP', (2.0, 3.2, 'measured: 2.3 at C2'), (2.2, 3.4, '2.5 at C4'), (2.4, 4.0, '3 at C7'), log=False),
        *along('strikeAt', (0.10, 0.135, 'an eighth of the string'), (0.10, 0.135, 'the same'), (0.045, 0.11, 'nearer the end')),
        Param('feltLoss', 0.01, 0.8, 'what felt loses'),
        Param('width', 0.002, 0.012, 'a hammer\'s tip'),
        Param('tilt', 0.01, 0.35, 'no hammer strikes quite straight'),
        Param('speed', 1.5, 7.0, 'filmed: up to 6 m/s'),
        Param('velocity:soft', 0.12, 0.7, 'a soft stroke against a hard one'),
        Param('velocity:mid', 0.3, 0.8, 'a middling one'),
        Param('knock', 3e-4, 0.1, 'the blow on the key bed'),
        Param('knockTime', 1.5e-3, 0.02, 'felt under the key'),
        Param('knockAt', 0.0, 0.01, 'about when the hammer strikes', log=False),
        Param('frame', 0.003, 1.0, 'what the iron hands on'),
        *along('damper', (2.0, 60.0, 'about 15 for such a felt on a bass string'), (0.4, 10.0, 'about 2 at middle C'), (0.2, 10.0, 'less at the top')),
        Param('land', 0.03, 0.15, 'how long a damper takes to settle'),
        Param('damperAt', 0.07, 0.25, 'over the hammer'),
        Param('damperLong', 0.02, 0.06, 'the felt\'s length'),
        Param('board.0', 1.1, 1.5, 'a 2 m grand'),
        Param('board.1', 1.2, 1.9, 'the same'),
        Param('thick', 0.006, 0.0105, 'spruce of 6 to 10 mm'),
        Param('boardStiff.0', 0.8e10, 1.6e10, 'spruce along its grain'),
        Param('boardStiff.1', 0.25e10, 1.6e10, 'across it, with ribs'),
        Param('boardKg', 480.0, 1000.0, 'spruce of 400 with its ribs and bridges spread over it'),
        Param('crown', 12.0, 40.0, 'part of a sphere: 18 m is usual'),
        Param('rim', 0.1, 0.8, 'the way round the case'),
        Param('boardLoss', 0.015, 0.035, 'a finished board loses 2%, give or take 1 (Ege and Boutillon)'),
        Param('boardLossHz', 3e-4, 0.01, 'more higher up'),
        Param('bridgeKg', 0.05, 1.5, 'the bridges, a few kg in all, at nine places'),
        *places('bassBridge', (.6, .92), (.65, .92), (.4, .85), (.6, .9)),
        *places('longBridge', (.5, .85), (.6, .92), (.3, .7), (.35, .75), (.06, .35), (.06, .35)),
        Param('mic.0', 0.1, 1.0, 'two microphones over the strings', log=False),
        Param('mic.1', 0.05, 1.2, 'the same', log=False),
        Param('mic.2', 0.17, 0.5, '12 cm over the strings, and those over the board'),
        Param('micGap', 0.1, 0.7, 'between the two'),
    ))}
