"""The bass guitar's and the electric guitar's fits: one instrument each, and one hand's place, pull and angle a note.

The recordings are straight from the pickups, no amp, so ours are too (`direct`). The bass has a low B string ours hasn't;
its notes of the open E, A, D and G strings and of the E string's third fret are used (the files' names are an octave
over their pitches).
"""
from .fits import Fit, Stroke
from .loss import RING
from .search import Param

HALF_TURN = 1.571
CENTS = 2**(1 / 48)   # a quarter of a semitone


def wood(neck_pickup: tuple[float, float], bridge_pickup: tuple[float, float], width: tuple[float, float]) -> tuple[Param, ...]:
    """what all strings share: their losses, the neck, the pickups and the hand"""
    return (
        Param('loss', 0.02, 3.0, 'an open string\'s low tones take from seconds to minutes to go: air and the ends'),
        Param('lossHz', 1e-6, 5e-3, 'the metal\'s own loss factor, up to a dull wound string\'s'),
        Param('lossOvertone', 1e-4, 1.0, 'what the windings rub, new strings to old'),
        Param('lossHz2', 1e-9, 3e-5, 'the air on the string'),
        Param('vertical', 1.0, 9.0, 'across the bridge it gives as little as along the body, or up to several times more'),
        Param('split', 1e-5, 3e-3, 'up and down against side to side: up to 5 cents apart'),
        Param('neckHz.0', 25.0, 900.0, 'a neck\'s bending and twisting tones'),
        Param('neckHz.1', 25.0, 900.0, 'another of them'),
        Param('neckQ.0', 2.0, 60.0, 'wood, held in a hand'),
        Param('neckQ.1', 2.0, 80.0, 'the same'),
        Param('neckKg.0', 0.1, 60.0, 'a part of a 3 to 5 kg instrument, many times that where the string hardly moves it'),
        Param('neckKg.1', 0.1, 60.0, 'the same'),
        Param('pickupNeck', *neck_pickup, 'where such pickups are, from the bridge'),
        Param('pickupBridge', *bridge_pickup, 'the same'),
        Param('blend', 0.01, 1.0, 'one pickup, the other, or both', log=False),
        Param('aperture', 0.004, 0.05, 'one coil\'s poles to a humbucker\'s two'),
        Param('offCentre', 5e-5, 5e-3, 'the string over its pole, or up to 5 mm to a side'),
        Param('coil.0', 500.0, 14000.0, 'a pickup with its cable: 2 to 8 kHz, lower with the tone turned down'),
        Param('coil.1', 0.3, 5.0, 'the same, by the volume and tone controls it feeds'),
        Param('handWidth', *width, 'what touches the string'),
        Param('handTime', 0.001, 0.15, 'how long a pull takes'),
        Param('handSlip', 2e-5, 5e-3, 'how long the string takes to leave it'),
        Param('touch', 1.0, 3000.0, 'what a fret takes of a string that meets it'),
        Param('action', 0.0007, 0.0032, 'the strings over the twelfth fret: as low as they are set, to high'),
        Param('relief', 2e-5, 7e-4, 'the neck\'s bow, straight to more than any maker advises'),
    )


def strings(hz: tuple[float, ...], tension: tuple[float, float], stiffness: tuple[float, ...], core: tuple[float, ...]) -> tuple[Param, ...]:
    """each string's own"""
    return tuple(p for i in range(len(hz)) for p in (
        Param(f'openHz.{i}', hz[i] / CENTS, hz[i] * CENTS, 'tuned by a tuner: within a quarter of a semitone'),
        Param(f'tension.{i}', *tension, 'the lightest to the heaviest set at this pitch'),
        Param(f'stiffness.{i}', stiffness[i] / 1.1, stiffness[i] * 1.1, 'measured on the recording: how far its overtones are stretched'),
        Param(f'core.{i}', core[i] * .65, core[i] * 1.6, 'the steel core of such a string, wound or plain'),
        Param(f'pole.{i}', 0.0015, 0.007, 'the string over the pickup: 1.5 to 7 mm'),
    ))


def hand(names: list[str], reach: float, deep: float) -> tuple[Param, ...]:
    """each note's own: no two are plucked alike"""
    return tuple(p for n in names for p in (
        Param(f'handAt:{n}', 0.02, reach, 'by the bridge, to the end of the neck'),
        Param(f'handAngle:{n}', 0.05, HALF_TURN, 'nearly straight up, to along the body', log=False),
        Param(f'handDeep:{n}', 0.0004, deep, 'a light pluck to one that has it on the frets'),
    ))


def plucked(name: str, take: str, pitch: int) -> Stroke:
    return Stroke(name, (take,), 1.0, 1.4, note=pitch)


BASS = [plucked(f'{n}-{v}', f'bass-{f}-{v}', p) for n, f, p in (('E', 'e2', 28), ('A', 'a2', 33), ('G-fretted', 'g2', 31), ('D', 'd3', 38), ('G', 'g3', 43)) for v in ('f', 'mf')]
GUITAR = [plucked(n, f'guitar-{n}', p) for n, p in (('e3', 40), ('a3', 45), ('d4', 50), ('g4', 55), ('b4', 59), ('e5', 64))]

STRINGS = {
    'bass': Fit(
        piece='bass', strokes=tuple(BASS), recorded={'direct': 1}, fade=RING, placed=0,
        params=(*wood((0.1, 0.28), (0.03, 0.13), (0.001, 0.03)),
                *strings((41.203, 55.0, 73.416, 97.999), (110.0, 260.0), (1.244e-4, 2.214e-4, 1.843e-4, 7.51e-5), (5.6e-4, 5.0e-4, 4.3e-4, 3.6e-4)),
                *hand([s.name for s in BASS], 0.32, 0.007))),
    'guitar': Fit(
        piece='guitar', strokes=tuple(GUITAR), recorded={'direct': 1}, fade=RING, placed=0,
        params=(*wood((0.1, 0.18), (0.03, 0.09), (0.0005, 0.012)),
                *strings((82.407, 110.0, 146.83, 196.0, 246.94, 329.63), (45.0, 125.0), (1.4e-4, 8.6e-5, 7.0e-5, 1.15e-4, 4.4e-5, 2.1e-5), (4.3e-4, 4.0e-4, 4.0e-4, 4.3e-4, 3.3e-4, 2.9e-4)),
                *hand([s.name for s in GUITAR], 0.25, 0.0045))),
}
