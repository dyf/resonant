"""The example songs, and the picture and levels of a render (python/resonant/picture.py):

    npm run runtime && uv run pytest test/native/test_picture.py
"""
import os
import re
import struct
import sys
import zlib

import numpy as np
import pytest

import renders as R
from together import together

PY = R.ROOT / 'build-native' / 'python'
pytestmark = [pytest.mark.side_by_side, pytest.mark.skipif(not (PY / 'resonant' / 'picture.py').exists() or not R.EXE.exists(),
                                reason='needs the Python module and resonant-render: uv sync && npm run runtime')]


@pytest.mark.parametrize('score', sorted(p for p in (R.ROOT / 'examples').iterdir() if p.is_file()), ids=lambda p: p.stem)
def test_examples_load(score):
    import resonant
    assert resonant.Session().load_score(score).events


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
    run = lambda *a: R.run(sys.executable, '-m', 'resonant', 'render', *a, '--threads', 1, env=env)
    (tmp_path / 'song.mid').write_bytes(SONG)
    r, song, n = together(lambda f: f(), (
        lambda: run('examples/song.txt', '-o', tmp_path / 'a.wav', '--spectrogram', tmp_path / 'a.png', '--seconds', 4),
        lambda: run(tmp_path / 'song.mid', '-o', tmp_path / 'b.wav'),
        lambda: R.run(R.EXE, tmp_path / 'song.mid', tmp_path / 'c.wav', '--threads', 1)))
    assert r.returncode == 0, r.stderr
    assert re.search(r'  kick +loud +-\d', r.stderr) and 'no sound' not in r.stderr, r.stderr
    assert read_png((tmp_path / 'a.png').read_bytes()).shape[1] == 1200
    assert '2 notes left out' in song.stderr
    assert '2 notes left out' in n.stderr
