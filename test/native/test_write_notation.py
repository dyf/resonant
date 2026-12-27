"""Scores that have only times, written in bars and beats (runtime/src/notation.cpp writeNotation, python/resonant/beats.py).

    npm run runtime && uv run pytest test/native/test_write_notation.py
"""
import json
import os
import random
import re
import subprocess
import sys

import pytest

import renders as R
from together import cores

PY = R.ROOT / 'build-native' / 'python'
pytestmark = [pytest.mark.side_by_side, pytest.mark.skipif(not (PY / 'resonant' / 'beats.py').exists(),
                                reason='needs the Python module: uv sync && npm run runtime')]
PASSAGES = sorted((R.ROOT / 'examples' / 'passages').glob('*.txt'))
each = pytest.mark.parametrize('path', PASSAGES, ids=lambda p: p.stem)


def bars_of(text):
    """a standard text's bars, as the engine takes them"""
    start, bars, now = 0.0, [], {}
    for w in (line.split() for line in text.splitlines()):
        if w[0] == 'start':
            start = float(w[1])
        if w[0] == 'bar':
            now = dict(now)
            for x in w[1:]:
                if x[0] == '"':
                    break
                if '/' in x:
                    now['beats'], now['unit'] = map(int, x.split('/'))
                else:
                    now['tempo'] = float(x)
            bars.append(now)
    return {'start': start, 'bars': bars}


def written(score, bars):
    import resonant
    text, left, _, off = resonant._resonant.write_notation(json.dumps(score), json.dumps(bars))
    assert resonant.standard_notation(text) == text, 'already in the standard spelling'
    return text, left, off


def places(text):
    """[(bar, beat, how far into it, line, what)], without the ms"""
    out, bar = [], -1
    for line in text.splitlines():
        head, _, rest = line.partition(' ')
        if head == 'bar':
            bar += 1
        elif head not in ('resonant', 'start', 'set', 'also', 'seed'):
            for q, cell in enumerate(rest.split('|')):
                steps = re.findall(r'\{[^}]*\}|\S+', cell)
                out += [(bar, q, round(k / len(steps), 4), head, re.sub(r'[+-]\d+$', '', x))
                        for k, s in enumerate(steps) for x in s.strip('{}').split() if x[0] not in '.-']
    return out


def shaken(score, ms, seed):
    """each piece's moments early or late at random"""
    rng, when = random.Random(seed), {}
    events = [{**e, 't': when.setdefault((e['piece'], e['t'], e.get('gesture') in ('pedal', 'foot')), max(0, e['t'] + rng.gauss(0, ms / 1000)))}
              for e in score['events']]
    return {**score, 'events': sorted(events, key=lambda e: e['t'])}


@each
def test_back_from_times(path):
    """a passage's times alone, in its own bars, come back on the steps they were written on, and play the same"""
    import resonant
    text = resonant.standard_notation(path.read_text(encoding='utf-8'))
    score = resonant.notation_score(text)
    back, left, off = written(score, bars_of(text))
    assert places(back) == places(text) and not left
    assert resonant.compare_scores(score, back).distance < 1e-6
    # (the swing passage is written loose, and Greensleeves' two voices share a string's vibrato)
    if path.stem not in ('swing', 'greensleeves'):
        want = [re.sub(r' "[^"]*"', '', x) for x in text.splitlines() if not x.startswith('also')]
        assert back.splitlines() == want and off < 1


def test_loose_playing():
    """with people's timing, nearly all of it stays on its step, and what is written still plays it to the ms"""
    import resonant
    for ms, least in ((3, 0.995), (6, 0.985), (10, 0.96)):
        kept = total = 0
        for path in PASSAGES:
            text = resonant.standard_notation(path.read_text(encoding='utf-8'))
            for seed in range(3):
                score = shaken(resonant.notation_score(text), ms, seed)
                back = written(score, bars_of(text))[0]
                assert resonant.compare_scores(score, back).distance < 0.006, (path.stem, ms, seed)
                got = places(back)
                for x in (truth := places(text)):
                    if x in got:
                        got.remove(x)
                        kept += 1
                total += len(truth)
        assert kept / total > least, (ms, kept / total)


def test_steps():
    """the coarsest that explain it: a triplet beside sixteenths, a late note on its step, a flam, each to the ms"""
    hit = lambda *ts: {'events': [{'t': t, 'piece': 'snare', 'gesture': 'strike', 'vel': 0.7} for t in ts]}
    bars = {'start': 0, 'bars': [{'beats': 4, 'unit': 4, 'tempo': 120}] * 2}
    line = lambda *ts: written(hit(*ts), bars)[0].splitlines()[2:]
    third = 0.5 / 3
    assert line(0, 0.125, 0.25, 0.375, 0.5, 0.5 + third, 0.5 + 2 * third, 1) == ['snare 7 7 7 7 | 7 7 7 | 7 | .']
    assert line(0, 0.5, 1.012, 1.5) == ['snare 7 | 7 | 7+12 | 7']
    assert line(0, 0.5, 0.97, 1, 1.5) == ['snare 7 | 7 | {7-30 7} | 7']
    assert line(0, 0.5, 1, 1.99) == ['snare 7 | 7 | 7 | .', 'bar', 'snare 7-10 | . | . | .'], 'early for the next bar'
    assert line(0, 0, 0.5) == ['snare 7 | 7 | . | .'], 'twice at once is once'


@pytest.mark.alone   # (warnings are the whole process's)
def test_what_it_leaves_out():
    import resonant
    n = lambda t, on, pitch, **k: {'t': t, 'piece': 'bass', 'gesture': 'note', 'on': on, 'pitch': pitch, **k}
    s = {'kit': {'snare': {'tension': 0.7, 'gridSize': {'cpu': 60}}, 'bass': {'backend': 'cpu'}}, 'master': {'volume': 0.5}, 'seed': 3, 'events': [
        {'t': 0, 'piece': 'snare', 'gesture': 'press', 'on': True, 'u': [0, 0]}, {'t': 1.9, 'piece': 'snare', 'set': {'tension': 0.4}},
        {'t': 0, 'piece': 'snare', 'gesture': 'strike', 'vel': 0.4}, n(0, True, 28), n(1, False, 28), n(1.5, True, 33),
        {'t': 2, 'piece': 'snare', 'gesture': 'strike', 'vel': 0.4}, {'t': 2, 'piece': 'guitar', 'gesture': 'chord', 'on': True, 'mute': True, 'frets': [0, 2, 2, 0, 0, 0]}]}
    with pytest.warns(UserWarning) as said:
        text = resonant.write_notation(s, tempo=120, metre='4/4')
    for what in ("the snare's gridSize", "the bass's backend", 'a finger on the snare', 'settings changed inside a bar', 'scratches on the guitar'):
        assert what in str(said[0].message)
    assert text.splitlines() == ['resonant 1', 'seed 3', 'set master volume=0.5', 'set snare tension=0.7', 'bar 4/4 120', 'snare 4 | . | . | .', 'bass E1 | - | . | A1',
                                 'set snare tension=0.4', 'bar', 'snare 4 | . | . | .', 'bass - | - | - | -']


def test_bends_and_quick_notes():
    """a pitch wheel's many small moves are thinned to the steps, a note played again while it rings lets go first"""
    import resonant
    ev = [{'t': 0, 'piece': 'guitar', 'gesture': 'note', 'on': True, 'pitch': 60, 'vel': 0.8}]
    ev += [{'t': 0.5 + i * 0.005, 'piece': 'guitar', 'gesture': 'bend', 'semis': i / 100, 'vib': 0} for i in range(101)]
    ev += [{'t': 1.5, 'piece': 'guitar', 'gesture': 'note', 'on': False, 'pitch': 60}]
    ev += [{'t': 2 + i * 0.5, 'piece': 'bass', 'gesture': 'note', 'on': True, 'pitch': 33, 'vel': 0.8} for i in range(4)]
    text = resonant.write_notation({'seconds': 4, 'events': ev}, tempo=120)
    guitar = next(x for x in text.splitlines() if x.startswith('guitar'))
    assert 3 <= guitar.count('^') <= 40 and '^1' in guitar and 'bass A1 | A1 | A1 | A1' in text
    # the wheel's path is kept to within a few hundredths of a semitone on average
    assert resonant.compare_scores({'seconds': 4, 'events': ev}, text).distance < 0.02


@pytest.mark.parametrize('name, tempo', [('rock', 112), ('swing', 176), ('blues', 66), ('bossa', 132), ('picking', 96)])
def test_a_tempo_given(name, tempo):
    """with its tempo said, a passage's beats are found"""
    import resonant
    score = resonant.notation_score((R.ROOT / 'examples' / 'passages' / f'{name}.txt').read_text(encoding='utf-8'))
    text = resonant.write_notation(score, tempo=tempo, metre='4/4')
    first = next(x for x in text.splitlines() if x.startswith('bar'))
    assert float(first.split()[-1]) == pytest.approx(tempo, rel=0.01)
    assert resonant.compare_scores(score, text).distance < 0.01


@each
def test_any_bars_play_the_same(path):
    """whatever tempo it finds, right or not, what it writes plays the same"""
    import resonant
    score = shaken(resonant.notation_score(path.read_text(encoding='utf-8')), 8, 1)
    text = resonant.write_notation(score)
    assert resonant.standard_notation(text) == text
    assert resonant.compare_scores(score, text).distance < 0.01


def test_examples():
    import resonant
    for name, tempo in (('groove', 120), ('song', 112), ('patterns', 100)):
        path = R.ROOT / 'examples' / f'{name}.json'
        text = resonant.write_notation(path)
        assert f'bar 4/4 {tempo}\n' in text, name
        assert resonant.compare_scores(path, text).distance < 0.01, name


def midi(tracks, division=480):
    vl = lambda n: bytes([n]) if n < 128 else bytes([0x80 | n >> 7, n & 127])
    out = b'MThd' + (6).to_bytes(4, 'big') + (1).to_bytes(2, 'big') + len(tracks).to_bytes(2, 'big') + division.to_bytes(2, 'big')
    for events in tracks:
        body = b''.join(vl(d) + b for d, b in events) + b'\0\xff\x2f\0'
        out += b'MTrk' + len(body).to_bytes(4, 'big') + body
    return out


def test_midi(tmp_path):
    """a MIDI file's own bars: its metres and tempos, one changing after a bar"""
    import resonant
    metre = lambda n, power: b'\xff\x58\x04' + bytes([n, power, 24, 8])
    tempo = lambda bpm: b'\xff\x51\x03' + round(6e7 / bpm).to_bytes(3, 'big')
    kick = lambda d: [(d, b'\x99\x24\x7f'), (60, b'\x89\x24\x40')]
    data = midi([[(0, metre(3, 2)), (0, tempo(90)), (1440, metre(6, 3)), (0, tempo(130))],
                 kick(0) + kick(420) + kick(420) + kick(420) + kick(60 * 3) + kick(180) + kick(180 + 720)])
    (tmp_path / 'a.mid').write_bytes(data)
    text = resonant.write_notation(tmp_path / 'a.mid')
    assert text.splitlines() == ['resonant 1', 'bar 3/4 90', 'kick X | X | X', 'bar 6/8 260', 'kick X | X | X | . | . | .', 'bar', 'kick X | . | . | . | . | .']
    assert resonant.compare_scores(tmp_path / 'a.mid', text).distance < 1e-3
    with cores(1):
        run = subprocess.run([sys.executable, '-m', 'resonant', 'notation', str(tmp_path / 'a.mid')], capture_output=True, text=True, env={**os.environ, 'PYTHONPATH': str(PY)})
    assert run.stdout == text, run.stderr
    other = resonant.write_notation(tmp_path / 'a.mid', metre='4/4')   # (or in others)
    assert '3/4' not in other and '4/4' in other and resonant.compare_scores(tmp_path / 'a.mid', other).distance < 0.01


def test_nothing_and_mistakes():
    import resonant
    assert resonant.write_notation({'events': []}) == 'resonant 1\nbar 4/4 120\n'
    one = {'events': [{'t': 0.7, 'piece': 'kick', 'gesture': 'strike', 'vel': 1}]}
    assert resonant.compare_scores(one, resonant.write_notation(one)).distance < 1e-3
    for bad, why in (({'tempo': 5}, 'a tempo is 10 to 1000'), ({'metre': '4'}, 'a metre is beats in the bar'), ({'metre': '4/5'}, 'a metre is')):
        with pytest.raises(ValueError, match=why):
            resonant.write_notation(one, **bad)
