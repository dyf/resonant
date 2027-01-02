"""The crash's, the ride's and the hi-hat's fits. The stick lands where the microphone hears it from (`strike`)."""
from .fits import HITS, Fit, Stroke
from .loss import CYMBAL
from .search import Param

OVER = 'what the stand holds overhead: '


def metal(stiff: tuple[float, float], stretch: tuple[float, float]) -> tuple[Param, ...]:
    """a hammered bronze plate"""
    return (
        Param('stiff', *stiff, 'bronze of 100 to 120 GPa over its settings\' thickness, a fifth thinner to a quarter thicker'),
        Param('stretch', *stretch, 'what bronze this thick does, a third to three times: its thinned rim stretches more easily'),
        Param('shoulder', 0.1, 1.0, 'thinner outside the bell: down to under half of its thickness'),
        Param('rim', 0.12, 1.0, 'thinned to a half at the rim, or not'),
        Param('uneven', 0.01, 0.5, 'smooth, to deeply hammered'),
        Param('spot', 0.05, 0.3, 'a hammer\'s dent, to several run together'),
        Param('ring', 4.0, 60.0, 'a cymbal left alone rings for up to a minute at the bottom'),
        Param('metal', 1e-8, 6e-5, 'bronze\'s own loss, hardly any'),
        Param('air', 1e-6, 5e-4, 'the sound it sends out, and what else grows so'),
        Param('heat', 0.5, 60.0, 'heat across bronze of 0.5 to 2 mm'),
    )


def stick() -> tuple[Param, ...]:
    return (
        Param('speed', 3.0, 16.0, 'a tap to a hard stroke, filmed'),
        Param('touch', 0.1, 1.0, 'a wood tip or shoulder on metal'),
    )


def over(high: tuple[float, float], x: tuple[float, float] = (-1.0, 1.0), y: tuple[float, float] = (-1.0, 1.0)) -> tuple[Param, ...]:
    """the microphone: how high, and how far aside for that (1: as far as it is high)"""
    return (
        Param('high', *high, OVER + '0.4 to 2 m, in radii'),
        Param('mic.0', *x, OVER + 'anywhere within 45 degrees of upright', log=False),
        Param('mic.1', *y, OVER + 'the same', log=False),
    )


def struck(name: str) -> tuple[Stroke, ...]:
    return (Stroke('hard', (f'{name}-2', f'{name}-1'), 1.0), Stroke('medium', (f'{name}-medium-1', f'{name}-medium-2'), 0.6, weight=.6),
            Stroke('soft', (f'{name}-soft-1', f'{name}-soft-2'), 0.3, weight=.4),
            # and as the page plays it live, and at its coarsest: a ride fitted on the fine grid alone rang there as bare tones
            Stroke('live', (f'{name}-2', f'{name}-1'), 1.0, weight=.5, settings={'gridSize': {'cpu': 48}}),
            Stroke('coarse', (f'{name}-2', f'{name}-1'), 1.0, weight=.4, settings={'gridSize': {'cpu': 36}}))


SOFTER = (Param('velocity:medium', 0.2, 1.0, 'under the hard one'), Param('velocity:soft', 0.05, 0.7, 'and softer'))
STAND = (
    Param('bell', 0.12, 0.35, 'a cup of 4 to 6 inches on 16 to 22'),
    Param('lift', 0.012, 0.12, 'dished by 0.3 to 3 cm'),
    Param('seat', 20.0, 250.0, 'resting on felts, loose under the wing nut'),
    Param('felt', 1e-5, 1e-2, 'felts that hardly touch, to ones that grip'),
)
LIVE = {'gridSize': {'cpu': 72}}
_X, _R = -0.52, 0.44   # the hi-hat's top cymbal on its grid: its middle, its radius

CYMBALS = {
    'crash': Fit(
        piece='crash', settings={'mic': [0.7656, 0.2021]}, low=90, lone=CYMBAL, strokes=struck('crash'), land=(0.0, 1.0), hits=HITS[:2],
        # (stiffer than 1.95, the page's 48 cells would take two steps a sample, and half the speed)
        params=(*metal((0.6, 1.92), (30, 1000)), *STAND, *stick(), Param('strike', 0.55, 0.99, 'on the edge, or half way in'), *over((1.5, 8.0)), *SOFTER)),
    'ride': Fit(
        piece='ride', settings={'mic': [0.6706, 0.9996]}, low=90,   # (compared from 200, a fit boomed at 125)
        lone=CYMBAL, strokes=struck('ride'), land=(0.0, 1.0), hits=HITS[:3], rough={'gridSize': {'cpu': 48}},
        # (stiffer than 1.34, the page's 48 cells would take two steps a sample, and half the speed)
        params=(*metal((1.2, 1.34), (150, 5000)), *STAND, *stick(), Param('strike', 0.4, 0.85, 'on the bow, between the bell and the edge'), *over((1.5, 8.0)), *SOFTER)),
    # one hat, its pedal in three places and stamped. Half open is heard by the microphone beside it; the foot by the one
    # over another kit, where a drum rings along at 320 Hz, so that is compared from over it
    'hihat': Fit(
        piece='hihat', settings={'mic': [-0.2939, -0.2152], 'pedal': 0.6}, quick={'gridSize': {'cpu': 96}}, rough=LIVE, hits=HITS, low=200, lone=CYMBAL, land=(_X, _R),
        notes=('stiff', 'shoulder', 'rim', 'uneven', 'spot', 'bell', 'lift', 'seat', 'clamp', 'bottom', 'strike', 'high', 'mic'), tap={'wash': 0, 'pedal': 0.3},
        strokes=(Stroke('open', ('naked-hat-open-oh-v3', 'naked-hat-open-oh-v2'), 1.0, weight=1.4, mic='over'),
                 Stroke('half', ('naked-hat-half-v3', 'naked-hat-half-v2'), 0.9, settings={'pedal': 0.61}, mic='near'),
                 Stroke('closed', ('naked-hat-closed-oh-v3', 'naked-hat-closed-oh-v2'), 0.9, 0.7, settings={'pedal': 0.72}, mic='over'),
                 Stroke('foot', ('hat-pedal-1', 'hat-pedal-2'), 1.0, 0.6, 0.8, settings={'pedal': 0.5}, mic='kit', gesture='foot', low=500),
                 # and as the page plays it live: fitted on the fine grid alone, it was dull there
                 Stroke('live', ('naked-hat-open-oh-v3', 'naked-hat-open-oh-v2'), 1.0, weight=.7, mic='over', settings=LIVE, like='open'),
                 Stroke('live-closed', ('naked-hat-closed-oh-v3', 'naked-hat-closed-oh-v2'), 0.9, 0.7, 0.5, mic='over', settings={'pedal': 0.72, **LIVE}, like='closed')),
        params=(*metal((1.0, 4.3), (200, 1500)), *stick(),
                Param('bell', 0.2, 0.5, 'a cup of 3 to 7 inches on 14'), Param('lift', 0.03, 0.17, 'dished by 0.6 to 3 cm'),
                Param('seat', 100.0, 3000.0, 'the clutch\'s felts, screwed down on it'), Param('clamp', 0.08, 0.14, 'felts of 3 to 5 cm'),
                Param('late', 0.05, 0.5, 'felt\'s loss factor'), Param('bottom', 0.6, 1.25, 'a pair is sold with a heavier bottom, or the player has turned it over'),
                Param('hard', 200.0, 20000.0, 'thin edges that bend as they touch, to bronze on bronze'), Param('sticky', 0.003, 3.0, 'edges that bounce, to ones that don\'t'),
                Param('rub', 1e-4, 0.1, 'sliding on each other'), Param('shut', 0.03, 5.0, 'held together by a foot'),
                Param('tilt', 0.1, 6.0, 'the screw under the bottom one, up to 6 mm at the edge'), Param('slit', 0.001, 0.08, 'the edges a millimetre apart, to as far apart as they go'),
                Param('strike', 0.6, 0.97, 'on the bow, to the edge'), Param('strike:closed', 0.55, 0.95, 'another place'), Param('strike:half', 0.55, 0.95, 'another place'),
                *over((2.0, 9.0), (_X - _R, _X + _R), (-_R, _R)),
                Param('high:half', 0.4, 3.0, 'the microphone beside it: 7 to 50 cm'), Param('high:foot', 2.0, 9.0, OVER + 'the other kit\'s'),
                *(Param(f'mic.{i}:{s}', a - far * _R, a + far * _R, 'another microphone, in its own place', log=False) for s, far in (('half', 2), ('foot', 1)) for i, a in enumerate((_X, 0.0))),
                Param('pedal:open', 0.2, 0.6, '3.5 mm to a hair apart'), Param('pedal:half', 0.58, 0.68, 'touching here and there'),
                Param('pedal:closed', 0.66, 0.98, 'pressed 0.3 to 1.5 mm past where they touch'), Param('pedal:foot', 0.1, 0.58, 'open, before the foot comes down'),
                Param('velocity:half', 0.4, 1.0, 'much the same stroke'), Param('velocity:closed', 0.4, 1.0, 'much the same stroke'))),
}
