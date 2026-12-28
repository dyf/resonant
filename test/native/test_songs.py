"""The song generator (python/resonant/songs.py, docs/songs.md): its library, that every song reads and sounds, that a seed
is a song, how varied they are, and the command. And a piece's level and pan, which its mixes use.

    npm run runtime && uv run pytest test/native/test_songs.py
"""
import json
import os
import re
import subprocess
import sys

import numpy as np
import pytest

import renders as R
from together import cores, rendered, session

PY = R.ROOT / 'build-native' / 'python'
pytestmark = [pytest.mark.side_by_side, pytest.mark.skipif(not (PY / 'resonant' / 'songs.py').exists(),
                                                           reason='needs the Python module: uv sync && npm run runtime')]
LIBRARY = sorted((R.ROOT / 'python' / 'resonant' / 'library').glob('*.txt'))
SMALL = {'snare': 6, 'hihat': 48, 'crash': 40, 'ride': 40}   # the page's grids: whether a note sounds is not theirs to say


def sounds(text, seconds=None):
    """a song's render, every note of it heard"""
    s = session().load_score(text)
    for p in set(s.kit) & set(SMALL):
        s.kit[p]['gridSize'] = {'cpu': SMALL[p]}
    r = rendered(s, seconds=seconds, stems=True)
    end = r.seconds - 0.1
    assert np.isfinite(r.mix).all()
    levels = r.levels()
    assert {p: v['silent'] for p, v in levels.items() if [t for t in v.get('silent', ()) if t < end]} == {}
    if any(e.get('gesture') == 'foot' and e['t'] < end for e in s.events):   # a foot stamped on a hi-hat already shut is not heard
        assert levels['hihat']['loud'] > -55
    return r


def test_the_library_is_songs():
    """fourteen or more, each its own style, with sections that come back, and none like another"""
    from resonant import songs
    texts = {p.stem: p.read_text(encoding='utf-8') for p in LIBRARY}
    assert len(texts) >= 14 and list(songs.library()) == sorted(texts)
    for name, song in songs.library().items():
        names = [n for n, _ in song.sections]
        assert names[-1] == 'end' and len(set(names)) < len(names) and sum(len(b) for _, b in song.sections) > 24, name
    like = {(a, b): songs.alike(texts[a], texts[b]) for a in texts for b in texts if a < b}
    assert max(like.values()) < 0.6, max(like, key=like.get)
    assert songs.alike(texts['funk'], texts['funk']) == 1


@pytest.mark.parametrize('path', LIBRARY, ids=lambda p: p.stem)
def test_the_library_plays(path):
    """every section's last bars, one after another"""
    from resonant import songs
    song, once = songs.parse(path.read_text(encoding='utf-8')), {}
    for name, bars in song.sections:
        once.setdefault(name, bars[-2:])
    sounds(songs.written([b for bars in once.values() for b in bars], song.settings))


def test_every_song_reads():
    """in the standard spelling, about as long as asked, and its about is about it"""
    import resonant
    from resonant import songs
    for n in range(1500):
        m = songs.song(7, n)
        assert resonant.standard_notation(m.text) == m.text
        if n % 10 == 0:
            s = resonant.notation_score(m.text)
            assert m.about['seconds'] == pytest.approx(s['seconds'] - 2, abs=0.02) and 8 < m.about['seconds'] < 120
            assert set(s['kit']) == set(m.about['pieces']) and s['events'] and min(e['t'] for e in s['events']) >= 0


@pytest.mark.parametrize('n', range(6))
def test_every_note_sounds(n):
    from resonant import songs
    r = sounds(songs.song(3, n, seconds=(8, 12)).text, 6)
    assert r.levels()['mix']['loud'] > -40


def test_a_seed_is_a_song():
    """the same for the same seed and number, in another process too; another for any other"""
    from resonant import songs
    a = songs.song(5, 2)
    assert songs.song(5, 2) == a and songs.song(5, 3).text != a.text and songs.song(6, 2).text != a.text
    env = {**os.environ, 'PYTHONPATH': str(PY), 'PYTHONHASHSEED': '12', 'PYTHONIOENCODING': 'utf-8'}
    out = subprocess.run([sys.executable, '-c', 'from resonant import songs; print(songs.song(5, 2).text, end="")'], env=env, capture_output=True, text=True, encoding='utf-8', check=True)
    assert out.stdout.replace('\r\n', '\n') == a.text
    # Python's random() is the same from version to version, and so is what is made of it
    c = songs.Chance('5 2')
    assert [c.whole(1, 6) for _ in range(8)] == CHANCE


CHANCE = [1, 2, 6, 4, 2, 5, 1, 5]


def test_what_is_asked_for():
    from resonant import songs
    assert {songs.song(1, n, 'waltz').about['style'] for n in range(5)} == {'waltz'}
    long = [songs.song(1, n, seconds=(100, 120)).about['seconds'] for n in range(5)]
    assert min(long) > 70
    with pytest.raises(ValueError, match='there is no style'):
        songs.song(style='polka')
    with pytest.raises(ValueError, match='seconds is from and to'):
        songs.song(seconds=(5, 2))


def test_variety():
    """what 150 songs cover: every style, all the ways of playing, tempos far apart, and none a copy of another"""
    from resonant import songs
    v = songs.variety([songs.song(1, n) for n in range(150)])
    assert len(v['styles']) == len(LIBRARY) and set(v['metres']) == {'4/4', '3/4', '6/8', '7/8'} and len(v['pieces']) == 10
    assert min(v['ways of playing'].values()) >= 2, v['ways of playing']
    assert v['tempos']['least'] < 80 and v['tempos']['most'] > 240 and v['keys'] > 50 and 40 < v['with a crescendo or a fade'] < 140
    assert v['most alike']['middle'] < 0.65 and v['most alike']['most'] < 0.95, v['most alike']


def test_one_piece_at_a_time():
    """two hands, and no piece twice at once: never a hi-hat, a ride and a crash together under the snare"""
    from resonant import songs
    for n in range(200):
        for _, bars in songs.parse(songs.song(2, n).text).sections:
            for b in bars:
                first = [p for p in ('crash', 'ride', 'hihat') if p in b.lines and b.lines[p][0][0][0][0] in '123456789X']
                assert len(first) <= 2, (n, first)


def test_the_command(tmp_path):
    """the songs, their audio and stems beside them, and the index; more of them added later"""
    env = {**os.environ, 'PYTHONPATH': str(PY)}

    def run(*args):
        with cores(1):
            return subprocess.run([sys.executable, '-m', 'resonant', 'songs', '-o', str(tmp_path), '--style', 'waltz', '--seconds', '2', '--threads', '1', *args],
                                  env=env, capture_output=True, text=True)
    # (a guitar on its own: quick to render)
    done = run('--first', '33', '--count', '1', '--stems', '--variety', '--rate', '32000')
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout)['songs'] == 1
    assert run('--count', '2', '--first', '1').returncode == 0
    index = [json.loads(x) for x in (tmp_path / 'songs.jsonl').read_text(encoding='utf-8').splitlines()]
    assert [e['file'] for e in index] == ['000001.txt', '000002.txt', '000033.txt']
    assert (tmp_path / '000033.wav').stat().st_size > 32000 and [p.name for p in (tmp_path / '000033').iterdir()] == ['guitar.wav']
    assert not (tmp_path / '000002.wav').exists()
    from resonant import songs
    assert (tmp_path / '000002.txt').read_text(encoding='utf-8') == songs.song(1, 2, 'waltz', (2, 2)).text
    bad = run('--seconds', 'long')
    assert bad.returncode == 1 and '--seconds is' in bad.stderr


def heard(x):
    """how loud it sounds (dB): the loudest 0.4 s, by the curve broadcasters measure loudness with (ITU-R BS.1770)"""
    n, z = len(x) + 48000, np.exp(-2j * np.pi * np.fft.rfftfreq(len(x) + 48000))
    h = (1.53512485958697 - 2.69169618940638 * z + 1.19839281085285 * z**2) / (1 - 1.69065929318241 * z + 0.73248077421585 * z**2)
    h *= (1 - 2 * z + z**2) / (1 - 1.99004745483398 * z + 0.99007225036621 * z**2)
    c = np.r_[0, np.cumsum(np.fft.irfft(np.fft.rfft(x, n) * h, n)**2)]
    return 10 * np.log10((c[19200:] - c[:-19200]).max() / 19200)


def test_the_balance():
    """the kit's levels against each other, as approved by ear (issue 110): the drums over the bass and the guitar, the
    cymbals under them. By loudness: a drum's peak is 21 dB over its energy, a strummed guitar's 8"""
    import resonant
    s = session().load_score('resonant 1\nset guitar drive=0.3\nbar 4/4 120 x2\nkick X | . | X | .\nsnare . | 9 | . | 9\n'
                             'hihat 86 | 86 | 86 | 86\nbass E1:8 E1:8 | E1:8 E1:8 | G1:8 G1:8 | A1:8 A1:8\n'
                             'guitar (0-2-2-1-0-0):8 - | u(0-2-2-1-0-0):8 - | (3-2-0-0-0-3):8 - | u(3-2-0-0-0-3):8 -\n'
                             'piano {E3:8 B3:8 E4:8 G#4:8} - | {E3:8 B3:8 E4:8 G#4:8} - | {G3:8 B3:8 D4:8 G4:8} - | {G3:8 B3:8 D4:8 G4:8} -\n'
                             'bar\nfloor . | . | 99 | 99\ntom1 99 | 99 | . | .\nbar\nride 86 | 86 | 86 | 86\ncrash . | . | . | 9\nbar\n')
    for p, g in SMALL.items():
        s.kit[p]['gridSize'] = {'cpu': g}
    r = rendered(s, stems=True)
    is_ = {p: heard(r.stems[p].astype(float) * g['gain']) for g in resonant.pieces() if (p := g['id']) in r.stems}
    over = {p: round(v - is_['snare'], 1) for p, v in is_.items()}
    assert over == {p: pytest.approx(v, abs=1.5) for p, v in BALANCE.items()}


BALANCE = {'kick': -0.8, 'snare': 0.0, 'hihat': -3.8, 'tom1': 3.9, 'floor': 1.5, 'crash': -3.5, 'ride': -10.6, 'bass': -2.2, 'guitar': -2.9, 'piano': -2.5}   # dB, against the snare


def test_level_and_pan():
    """a piece's fader: dB on what it has in the kit's mix, not on its stem; its pan; both moved on the way without a click"""
    def play(at=None, **settings):
        s = session().add('kick', **{} if at else settings).master(volume=0.05, room=0).strike('kick', 0.8, at=0.1)
        if at:
            s.set('kick', at=at, **settings)
        return rendered(s, seconds=0.6, stems=True)
    flat, down, left, moved = play(), play(level=-12), play(pan=-1), play(at=0.3, level=-60)
    peak = lambda r: np.abs(r.mix).max(1)
    assert np.array_equal(flat.stems['kick'], down.stems['kick'])
    assert peak(down) == pytest.approx(peak(flat) * 10 ** (-12 / 20), rel=0.02)
    assert peak(left)[1] < 1e-3 * peak(left)[0] and peak(left)[0] > peak(flat)[0]
    assert down.levels()['kick']['loud'] == pytest.approx(flat.levels()['kick']['loud'] - 12, abs=0.11)
    a, b = int(0.27 * 48000), int(0.32 * 48000)   # (a setting acts when it is handed over, up to 27 ms early)
    assert np.array_equal(moved.mix[:, :a], flat.mix[:, :a]) and np.abs(moved.mix[:, b:]).max() < 0.02 * np.abs(flat.mix[:, b:]).max()
    assert np.abs(np.diff(moved.mix[:, a:b])).max() < 3 * np.abs(np.diff(flat.mix[:, a:b])).max() + 1e-6
    with pytest.raises(ValueError, match=re.escape('level')):
        session().add('kick', level=40)
