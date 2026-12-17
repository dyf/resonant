"""Patterns in a score (runtime/src/patterns.cpp) and the picture and levels of a render (python/resonant/picture.py):

    npm run runtime && uv run pytest test/native/test_patterns.py
"""
import json
import os
import re
import struct
import subprocess
import sys
import zlib

import numpy as np
import pytest

import renders as R

PY = R.ROOT / 'build-native' / 'python'
pytestmark = pytest.mark.skipif(not (PY / 'resonant' / 'picture.py').exists() or not R.EXE.exists(),
                                reason='needs the Python module and resonant-render: uv sync && npm run runtime')
if str(PY) not in sys.path:
    sys.path.insert(0, str(PY))


def events(patterns, **score):
    import resonant
    return resonant.Session().load_score({'patterns': patterns, **score}).events


def hits(evs, piece):
    return [(round(e['t'], 9), e['vel']) for e in evs if e['piece'] == piece]


def test_strokes():
    """a character a step, sixteenths at 120 unless the score says; bars and spaces are only for reading"""
    e = events({'snare': 'x-X. | g-3-', 'kick': 'X---'})
    assert hits(e, 'snare') == [(0, 0.7), (0.25, 1), (0.5, 0.3), (0.75, 0.3)]
    assert hits(e, 'kick') == [(0, 1), (0.5, 1)], 'a shorter pattern repeats'
    assert [x['t'] for x in e] == sorted(x['t'] for x in e)
    assert hits(events({'snare': '-x'}, tempo=60), 'snare') == [(0.25, 0.7)]


def test_sections():
    """one after another, each with its own steps, tempo and repeats"""
    e = events([{'play': {'snare': 'x---'}, 'repeat': 2}, {'play': {'snare': 'xxx'}, 'steps': 3, 'tempo': 60}, {'snare': 'X'}])
    assert [t for t, _ in hits(e, 'snare')] == pytest.approx([0, 0.5, 1, 1 + 1 / 3, 1 + 2 / 3, 2])
    swung = events([{'play': {'hihat': 'xxxx'}, 'swing': 1, 'steps': 2}], tempo=60)
    assert [t for t, _ in hits(swung, 'hihat')] == pytest.approx([0, 2 / 3, 1, 5 / 3]), 'swung as triplets'


def test_notes_and_chords():
    def short(e):
        return (round(e['t'], 6), e['gesture'], e['on'], e.get('pitch', e.get('frets')), e.get('vel'))
    bass = [short(e) for e in events({'bass': 'E1! - . F#2 Bb1 -'})]
    assert bass == [(0, 'note', True, 28, 1), (0.25, 'note', False, 28, None), (0.375, 'note', True, 42, 0.8),
                    (0.5, 'note', False, 42, None), (0.5, 'note', True, 34, 0.8), (0.75, 'note', False, 34, None)]
    em = [0, 2, 2, 0, 0, 0]
    guitar = [short(e) for e in events([{'play': {'guitar': '(Em) - E4 .'}}])]
    assert guitar == [(0, 'chord', True, em, 0.8), (0.25, 'chord', False, None, None), (0.25, 'note', True, 64, 0.8),
                      (0.375, 'note', False, 64, None)]


def test_chords_by_their_frets():
    """a chord anywhere on the neck, as its frets from the lowest string; a named one is the same as its frets; the named
    ones are the chords they say; the bass has four strings"""
    def frets(piece, text):
        return [(e['frets'], e['vel']) for e in events({piece: text}) if e['on']]
    assert frets('guitar', '(x-x-7-9-10-x) (22-0-x-x-x-12)!') == [([None, None, 7, 9, 10, None], 0.8), ([22, 0, None, None, None, 12], 1)]
    assert frets('guitar', '(Em)') == frets('guitar', '(0-2-2-0-0-0)')
    assert frets('bass', '(x-x-7-9)') == [([None, None, 7, 9], 0.8)]
    tones = {'A7': {9, 1, 4, 7}, 'Am7': {9, 0, 4, 7}, 'D9': {2, 6, 9, 0, 4}, 'E9': {4, 8, 11, 2, 6}, 'A9': {9, 1, 4, 7, 11}}
    for name, want in tones.items():   # (a step alone is on the beat: a downstroke)
        (shape, _), = frets('guitar', f'({name})')
        assert {(o + f) % 12 for o, f in zip([40, 45, 50, 55, 59, 64], shape) if f is not None} == want, name


def test_strums():
    """the hand swings down on the beat and up between; a scratch (x) is muted, on the strings of the chord or note before
    it (the first: after), and lets nothing ring"""
    def strums(piece, text, **section):
        return [(round(e['t'] * 8), e['on'], e.get('frets'), e.get('up', False), e.get('mute', False), e.get('vel'))
                for e in events([{'play': {piece: text}, **section}])]
    em, am7, none = [0, 2, 2, 0, 0, 0], [None, None, 5, 5, 5, 5], None
    assert strums('guitar', 'x (Em) x! (Am7)! - x') == [
        (0, True, em, False, True, 0.65), (1, True, em, True, False, 0.8), (2, False, none, False, False, None),
        (2, True, em, False, True, 0.85), (3, True, am7, True, False, 1), (5, False, none, False, False, None),
        (5, True, am7, True, True, 0.65)]
    triplets = [up for _, on, _, up, _, _ in strums('guitar', '(Em) (Em) (Em) (Em) (Em) (Em)', steps=3, tempo=160) if on]
    assert triplets == [False, True, False] * 2, 'down on every beat'
    assert strums('bass', 'G1 x')[2][2:5] == ([3, None, None, None], True, True)


@pytest.mark.parametrize('score', sorted((R.ROOT / 'examples').glob('*.json')), ids=lambda p: p.stem)
def test_examples_load(score):
    import resonant
    assert resonant.Session().load_score(score).events


def test_feel():
    """feel moves strokes off the grid and varies their strength, by as much as it says; none leaves them exactly"""
    play = {'hihat': 'x-x-x-x-', 'snare': '----x---'}
    grid = [{'play': play, 'repeat': 100}]
    exact, half, full = (hits(events(grid, **f), 'hihat') for f in ({}, {'feel': 0.5}, {'feel': 1}))
    assert exact == hits(events(grid, feel=0), 'hihat') == [(i / 4, 0.7) for i in range(400)]
    late, hard = np.array([np.subtract(h, exact) for h in (half, full)]).transpose(2, 0, 1)
    assert 0.010 < late[1].std() < 0.016 and abs(late[1].mean()) < 0.003 and abs(late[1]).max() < 0.3 * 0.125 + 1e-9
    free = abs(late[1]) < 0.3 * 0.125 - 1e-6   # (not stopped at 0.3 of a step)
    assert free.sum() > 390 and late[0][free] == pytest.approx(late[1][free] / 2, abs=1e-6), 'half the feel is half as far'
    assert 0.07 < (hard[1] / 0.7).std() < 0.17 and 0.48 < hard[0].std() / hard[1].std() < 0.55
    on, off = hard[1][::2].mean(), hard[1][1::2].mean()
    assert on - off > 0.06, 'harder on the beat than between'
    # the band wanders together: what two pieces play at once is closer than each is to the grid
    e = events([{'play': {'kick': 'x---', 'snare': 'x---'}, 'repeat': 400}], feel=1)
    k, s = (np.array([t for t, _ in hits(e, p)]) - np.arange(400) / 2 for p in ('kick', 'snare'))
    assert np.corrcoef(k, s)[0, 1] > 0.2 and not np.array_equal(k, s)


def test_feel_is_repeatable():
    """the same for a seed, another for another; what else plays changes nothing, nor does a section before it"""
    import resonant
    play = {'hihat': 'x-x-x-x-'}
    a = events([{'play': play, 'repeat': 8}], feel=0.7)
    assert a == events([{'play': play, 'repeat': 8}], feel=0.7) == events([{'play': play, 'repeat': 8}], feel=0.7, seed=1)
    assert a != events([{'play': play, 'repeat': 8}], feel=0.7, seed=2)
    assert a == resonant.Session(seed=1).load_score({'patterns': [{'play': play, 'repeat': 8, 'feel': 0.7}], 'seed': 2}).events
    both = events([{'play': {**play, 'kick': 'x-------'}, 'repeat': 8}], feel=0.7)
    assert a == [e for e in both if e['piece'] == 'hihat']
    s = resonant.Session().pattern(play, feel=0.7).pattern(play, feel=0.7)
    t = [h for h, _ in hits(s.events, 'hihat')]
    assert not np.allclose(np.array(t[4:]) - 0.5, t[:4], atol=1e-4), 'a repeat is not a copy'


def test_feel_keeps_the_order():
    """however loose and fast, swung or not, steps stay in order and each note ends by when the next begins, across
    sections of different feel too; nothing comes before the start"""
    secs = [{'play': {'bass': 'E1 E1 - E1', 'hihat': 'xxxx'}, 'repeat': 40, 'swing': i % 2, 'feel': f, 'tempo': b}
            for i, (f, b) in enumerate([(1, 200), (0, 400), (1, 60), (0.2, 900), (1, 120)] * 3)]
    e = events(secs)
    assert min(x['t'] for x in e) >= 0
    hat = [t for t, _ in hits(e, 'hihat')]
    assert len(hat) == 160 * 15 and (np.diff(hat) > 0).all()
    ringing = False
    for x in (x for x in e if x['piece'] == 'bass'):   # in the order they play
        assert x['on'] != ringing, f"two {'on' if x['on'] else 'off'} in a row at {x['t']} s"
        ringing = x['on']
    assert not ringing


@pytest.mark.parametrize('score, why', [
    ({'patterns': {'snaer': 'x'}}, "no piece 'snaer'"),
    ({'patterns': {'snare': 'x-y-'}}, "snare's pattern, step 3, is 'y': a step is x"),
    ({'patterns': {'snare': 'x--', 'hihat': 'x-x-x-x-'}}, "snare's pattern has 3 steps and hihat's 8"),
    ({'patterns': {'snare': ' | '}}, "snare's pattern has no steps"),
    ({'patterns': {'snare': 1}}, 'must be text'),
    ({'patterns': {}}, 'must be an object'),
    ({'patterns': 'x-x-'}, 'must be an object .* or a list of sections'),
    ({'patterns': {'bass': 'E1 H2'}}, "step 2, is 'H2': a step is a note"),
    ({'patterns': {'bass': 'E1 . -'}}, 'step 3, .* none is ringing'),
    ({'patterns': {'bass': 'E1 E5'}}, r'the bass plays notes 28 to 63 \(this is 76\)'),
    ({'patterns': {'bass': '(Em)'}}, "the named chords are the guitar's"),
    ({'patterns': {'guitar': '(Q)'}}, 'no such chord; there are A5'),
    ({'patterns': {'guitar': '. (x-x-7-9-23-x)'}}, r"step 2, .*a fret is 0 \(open\) to 22, or x \(not played\), not '23'"),
    ({'patterns': {'guitar': '(x-x-7--9-x)'}}, "a fret is .* not ''"),
    ({'patterns': {'guitar': '(x-x-7-9-1O-x)'}}, "a fret is .* not '1O'"),
    ({'patterns': {'guitar': '. x .'}}, r'step 2, is a scratch \(x\), .* has none'),
    ({'patterns': {'guitar': '(Em) x -'}}, 'step 3, .* none is ringing'),
    ({'patterns': {'guitar': '(x-7-9-10)'}}, 'that is 4 strings, and it has 6'),
    ({'patterns': {'guitar': '(x-x-x-x-x-x)'}}, 'that plays no string'),
    ({'patterns': {'bass': '(x-x-7-21)'}}, 'a fret is 0 .* to 20'),
    ({'patterns': [{'snare': 'x'}, {'play': {'snare': 'x'}, 'repeats': 2}]}, "section 2: there is no 'repeats'"),
    ({'patterns': [{'play': {'snare': 'x'}, 'steps': 2.5}]}, 'steps .* must be a whole number from 1 to 64'),
    ({'patterns': {'snare': 'x'}, 'tempo': 0}, 'tempo must be a number from 10'),
    ({'tempo': 100, 'events': []}, "tempo is the patterns'"),
    ({'feel': 0.5, 'events': []}, "feel is the patterns'"),
    ({'patterns': {'snare': 'x'}, 'feel': 1.5}, 'feel must be a number from 0 to 1'),
    ({'patterns': [{'play': {'snare': 'x'}, 'feel': 'loose'}]}, 'section 1: feel must be a number'),
])
def test_mistakes(score, why, tmp_path):
    import resonant
    with pytest.raises(ValueError, match=why):
        resonant.Session().load_score(score)
    (tmp_path / 's.json').write_text(json.dumps(score), encoding='utf-8')
    r = subprocess.run([str(R.EXE), str(tmp_path / 's.json'), str(tmp_path / 'o.wav')], capture_output=True, text=True)
    assert r.returncode == 1 and re.search(why, r.stderr), r.stderr


def test_the_same_in_every_way_in(tmp_path):
    """a score's patterns, the events they stand for and Session.pattern render to the same bytes, and in
    resonant-render; events beside patterns play too"""
    import resonant
    play = {'snare': '--x-', 'bass': 'E1 - . .'}
    score = {'tempo': 90, 'kit': {'snare': {}, 'bass': {}}, 'events': [R.hit(0.1, 'snare', 0.5)],
             'patterns': [{'play': play, 'repeat': 2, 'swing': 0.5, 'feel': 0.6}, {'snare': 'X'}], 'seconds': 2, 'seed': 7}
    s = resonant.Session().load_score(score)
    a = s.render().mix
    assert np.array_equal(a, resonant.Session().load_score(s.score()).render().mix)
    b = (resonant.Session(seed=7).add('snare').add('bass').strike('snare', 0.5, at=0.1)
         .pattern(play, tempo=90, repeat=2, swing=0.5, feel=0.6).pattern({'snare': 'X'}, tempo=90))
    assert np.array_equal(a, b.render(seconds=2).mix)
    (tmp_path / 's.json').write_text(json.dumps(score), encoding='utf-8')
    subprocess.run([str(R.EXE), str(tmp_path / 's.json'), str(tmp_path / 'o.wav')], check=True, capture_output=True)
    assert np.array_equal(a, R.read_wav(tmp_path / 'o.wav'))
    subprocess.run([str(R.EXE), str(tmp_path / 's.json'), str(tmp_path / 'o.wav'), '--seed', '3'], check=True, capture_output=True)
    other = resonant.Session(seed=3).load_score(score).render().mix
    assert np.array_equal(other, R.read_wav(tmp_path / 'o.wav')) and not np.array_equal(other, a), '--seed is the feel\'s too'
    c = resonant.Session().pattern({'snare': 'x'}, at=1.5).pattern({'snare': 'x'})
    assert [e['t'] for e in c.events] == [1.5, 1.625], 'at, and the next where it ended'


def read_png(b):
    assert b[:8] == b'\x89PNG\r\n\x1a\n'
    i, data, size = 8, b'', None
    while i < len(b):
        n, kind = struct.unpack('>I4s', b[i:i + 8])
        body = b[i + 8:i + 8 + n]
        assert struct.unpack('>I', b[i + 8 + n:i + 12 + n])[0] == zlib.crc32(kind + body)
        if kind == b'IHDR':
            size = struct.unpack('>IIBBBBB', body)
        elif kind == b'IDAT':
            data += body
        i += 12 + n
    w, h = size[:2]
    rows = np.frombuffer(zlib.decompress(data), np.uint8).reshape(h, 1 + 3 * w)
    assert size[2:] == (8, 2, 0, 0, 0) and not rows[:, 0].any()
    return rows[:, 1:].reshape(h, w, 3)


def test_spectrogram_shows_the_sound(tmp_path):
    """a tone is dark at its own frequency, from when it starts; a silent strip is blank"""
    import resonant
    rate, n = 48000, 96000
    t = np.arange(n) / rate
    tone = np.where(t >= 1, 0.5 * np.sin(2 * np.pi * 1000 * t), 0).astype(np.float32)
    r = resonant.Render(mix=np.stack([tone, tone]), rate=rate, stems={'ride': np.zeros(n, np.float32), 'snare': tone},
                        events=[R.hit(1.0, 'snare')])
    r.spectrogram(tmp_path / 'a.png', width=800)
    img = read_png((tmp_path / 'a.png').read_bytes())
    assert img.shape[1] == 800
    W = 800 - 190 - 24
    mix = img[26:176, 190:190 + W].sum(2).astype(int)   # dark: small
    assert mix[:, :W // 2 - 20].min() == 3 * 255, 'ink before the tone starts'
    row = mix[:, W * 3 // 4].argmin()
    want = np.log(16000 / 1000) / np.log(16000 / 30) * 149
    assert abs(row - want) <= 2, f'the tone is drawn at row {row}, not {want:.0f}'
    snare = 26 + 150 + 14 + 16   # in the kit's order: the snare's strip is above the ride's
    assert img[snare:snare + 100, 190 + W * 3 // 4].min() < 80
    assert img[snare - 10:snare - 1, 190 + W // 2].max() < 60, 'no tick over the hit'
    ride = snare + 100 + 14 + 16
    assert img[ride:ride + 100, 190:190 + W].min() == 255, 'a silent strip has ink'
    with pytest.raises(ValueError, match='pixels wide'):
        r.spectrogram(tmp_path / 'a.png', width=100)


def test_levels():
    import resonant
    gain = {p['id']: p['gain'] for p in resonant.pieces()}
    x = np.full(48000, 0.1, np.float32)
    r = resonant.Render(mix=np.stack([x, x]), rate=48000, stems={'snare': x, 'bass': np.zeros_like(x)},
                        events=[R.hit(0.2, 'snare'), R.note(0.3, 'bass', 40), R.note(0.5, 'bass', 40, on=False)])
    v = r.levels()
    assert list(v) == ['mix', 'snare', 'bass'] and v['mix'] == {'loud': -20, 'peak': -20}
    assert v['snare']['loud'] == pytest.approx(-20 + 20 * np.log10(gain['snare']), abs=0.06) and v['snare']['silent'] == []
    assert v['bass'] == {'loud': -120, 'peak': -120, 'silent': [0.3]}
    # a real one: a stroke at no velocity is silent, the next is not
    r = resonant.Session().strike('kick', 0, at=0.1).strike('kick', 0.8, at=0.4).render(seconds=0.8, stems=True)
    assert r.levels()['kick']['silent'] == [0.1]


def test_command(tmp_path):
    """resonant render --spectrogram, on the example; a MIDI file's notes left out are counted"""
    from test_midi import SONG
    env = dict(os.environ, PYTHONPATH=str(PY))
    run = lambda *a: subprocess.run([sys.executable, '-m', 'resonant', 'render', *map(str, a)], capture_output=True, text=True,
                                    env=env, cwd=R.ROOT)
    r = run('examples/patterns.json', '-o', tmp_path / 'a.wav', '--spectrogram', tmp_path / 'a.png')
    assert r.returncode == 0, r.stderr
    assert re.search(r'  kick +loud +-\d', r.stderr) and 'no sound' not in r.stderr, r.stderr
    assert read_png((tmp_path / 'a.png').read_bytes()).shape[1] == 1200
    (tmp_path / 'song.mid').write_bytes(SONG)
    assert '2 notes left out' in run(tmp_path / 'song.mid', '-o', tmp_path / 'b.wav').stderr
    n = subprocess.run([str(R.EXE), str(tmp_path / 'song.mid'), str(tmp_path / 'c.wav')], capture_output=True, text=True)
    assert '2 notes left out' in n.stderr
