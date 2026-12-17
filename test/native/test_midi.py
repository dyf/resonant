"""MIDI files as scores (docs/native.md, step 10): runtime/src/midi.cpp turns a Standard MIDI File into the score the
page's live MIDI would play (src/app/midi.js, with src/core/kit.js midiMap), and resonant-render, the Python package
and the resonant command take MIDI files:

    npm run runtime && uv run pytest test/native/test_midi.py

The files here are written by smf() below, byte by byte, to say exactly what is in them.
"""
import json
import os
import subprocess
import sys

import pytest

import renders as R

PY = R.ROOT / 'build-native' / 'python'
pytestmark = pytest.mark.skipif(not (PY / 'resonant' / 'cli.py').exists() or not R.EXE.exists(),
                                reason='needs the Python module and resonant-render: uv sync && npm run runtime')
if str(PY) not in sys.path:
    sys.path.insert(0, str(PY))


def varlen(n):
    out = [n & 0x7f]
    n >>= 7
    while n:
        out.insert(0, 0x80 | (n & 0x7f))
        n >>= 7
    return bytes(out)


def track(events):
    """events: [(delta ticks, bytes)] -> an MTrk chunk, with its end"""
    body = b''.join(varlen(d) + bytes(b) for d, b in events) + b'\x00\xff\x2f\x00'
    return b'MTrk' + len(body).to_bytes(4, 'big') + body


def smf(tracks, division=480, fmt=1):
    return b'MThd' + (6).to_bytes(4, 'big') + fmt.to_bytes(2, 'big') + len(tracks).to_bytes(2, 'big') + \
        division.to_bytes(2, 'big') + b''.join(tracks)


def tempo(bpm):
    us = round(60e6 / bpm)
    return [0xff, 0x51, 3, us >> 16, (us >> 8) & 0xff, us & 0xff]


# ppq 480: 120 beats a minute (0.5 s a beat) for 960 ticks (1 s), then 60 (1 s a beat)
SONG = smf([
    track([(0, tempo(120)), (960, tempo(60))]),
    track([
        (0, [0x99, 36, 127]),              # kick, channel 10
        (0, [0x99, 99, 100]),              # no piece plays note 99: left out
        (480, [0x99, 38, 64]),             # snare at 0.5 s
        (0, [51, 127]),                    # running status: the ride (its spot, velocity x0.85) at 0.5 s
        (0, [0xf0, 2, 0x7e, 0xf7]),        # a system exclusive message: skipped, running status cancelled
        (240, [0x99, 44, 100]),            # the hi-hat's pedal note at 0.75 s: foot down, up 90 ms later
        (0, [0xb9, 4, 0]),                 # the foot controller: open, then slammed shut (a jump: fast)
        (240, [0xb9, 4, 127]),             # at 1.0 s
        (0, [0x99, 46, 127]),              # open hi-hat at 1.0 s (the tempo changes here)
        (480, [0x99, 37, 127]),            # side stick at 2.0 s: near the rim, velocity x0.4
    ]),
    track([
        (0, [0x91, 64, 100]),              # channel 2: the guitar
        (960, [0x91, 64, 0]),              # a note on at velocity 0 is its off, at 1.0 s
        (0, [0x90, 40, 127]),              # channel 1: the bass
        (480, [0xe0, 0, 0x60]),            # the pitch wheel, up a semitone at 2.0 s
        (0, [0xb0, 1, 127]),               # the mod wheel: vibrato
        (0, [0x80, 40, 0]),
        (0, [0x90, 100, 127]),             # higher than the bass goes: left out
        (0, [0x80, 100, 0]),
    ]),
])

WANT = [
    {'t': 0, 'piece': 'kick', 'gesture': 'strike', 'vel': 1},
    {'t': 0, 'piece': 'guitar', 'gesture': 'note', 'on': True, 'pitch': 64, 'vel': 100 / 127},
    {'t': 0.5, 'piece': 'snare', 'gesture': 'strike', 'vel': 64 / 127},
    {'t': 0.5, 'piece': 'ride', 'gesture': 'strike', 'u': [0.5, 0.1], 'vel': 0.85},
    {'t': 0.75, 'piece': 'hihat', 'gesture': 'foot', 'down': True},
    {'t': 0.75, 'piece': 'hihat', 'gesture': 'pedal', 'value': 0, 'fast': False, 'follow': True},
    {'t': 0.84, 'piece': 'hihat', 'gesture': 'foot', 'down': False},
    {'t': 1.0, 'piece': 'hihat', 'gesture': 'pedal', 'value': 1, 'fast': True, 'follow': True},
    {'t': 1.0, 'piece': 'hihat', 'gesture': 'strike', 'vel': 1},
    {'t': 1.0, 'piece': 'guitar', 'gesture': 'note', 'on': False, 'pitch': 64, 'vel': 0},
    {'t': 1.0, 'piece': 'bass', 'gesture': 'note', 'on': True, 'pitch': 40, 'vel': 1},
    {'t': 2.0, 'piece': 'snare', 'gesture': 'strike', 'u': [0.88, 0.2], 'vel': 0.4},
    {'t': 2.0, 'piece': 'bass', 'gesture': 'bend', 'semis': 1, 'vib': 0},
    {'t': 2.0, 'piece': 'bass', 'gesture': 'bend', 'semis': 1, 'vib': 0.6},
    {'t': 2.0, 'piece': 'bass', 'gesture': 'note', 'on': False, 'pitch': 40, 'vel': 0},
]


def close(a, b):
    if isinstance(a, dict):
        return isinstance(b, dict) and list(a) == list(b) and all(close(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(map(close, a, b))
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (int, float)):
        return isinstance(b, (int, float)) and abs(a - b) < 1e-12
    return a == b


def test_the_score():
    import resonant
    s = resonant.midi_score(SONG)
    assert list(s['kit']) == ['kick', 'snare', 'hihat', 'ride', 'bass', 'guitar']   # the kit's order
    got = s['events']
    assert len(got) == len(WANT), json.dumps(got, indent=1)
    for i, (g, w) in enumerate(zip(got, WANT)):
        assert close(g, w), f'event {i}: {g} (want {w})'


def test_smpte_and_format_0():
    import resonant
    # 25 frames a second, 40 ticks a frame: 1000 ticks a second; one track (format 0), tempo meta ignored
    song = smf([track([(0, tempo(60)), (0, [0x99, 36, 127]), (1500, [0x99, 38, 127])])], division=0x10000 - (25 << 8) + 40, fmt=0)
    ev = resonant.midi_score(song)['events']
    assert [(e['piece'], e['t']) for e in ev] == [('kick', 0), ('snare', 1.5)]


def test_errors():
    import resonant
    for data, why in [(b'RIFF....', 'not a MIDI file'), (SONG[:40], 'past the end'), (smf([], division=0), 'division'),
                      (smf([track([(0, [0x40, 1])])]), 'no status')]:
        with pytest.raises(ValueError, match=why):
            resonant.midi_score(data)


def test_renders_as_its_score(tmp_path):
    """resonant-render plays a MIDI file as the score it makes; the resonant command too, and `resonant midi` writes
    that score."""
    import resonant
    (tmp_path / 'song.mid').write_bytes(SONG)
    (tmp_path / 'song.json').write_text(json.dumps(resonant.midi_score(SONG)), encoding='utf-8')
    run = lambda *a: subprocess.run([str(x) for x in a], capture_output=True, text=True, cwd=R.ROOT)
    a = run(R.EXE, tmp_path / 'song.mid', tmp_path / 'a.wav')
    b = run(R.EXE, tmp_path / 'song.json', tmp_path / 'b.wav')
    assert a.returncode == 0 and b.returncode == 0, a.stderr + b.stderr
    assert (tmp_path / 'a.wav').read_bytes() == (tmp_path / 'b.wav').read_bytes()
    mix = R.read_wav(tmp_path / 'a.wav')
    assert mix.shape[1] == round(4.0 * 48000) and abs(mix).max() > 0.01   # the last event at 2 s and the 2 s tail

    env = dict(os.environ, PYTHONPATH=str(PY))
    cli = lambda *a: subprocess.run([sys.executable, '-m', 'resonant', *map(str, a)], capture_output=True, text=True, env=env, cwd=R.ROOT)
    c = cli('render', tmp_path / 'song.mid', '-o', tmp_path / 'c.wav')
    assert c.returncode == 0, c.stderr
    assert (tmp_path / 'c.wav').read_bytes() == (tmp_path / 'a.wav').read_bytes()
    d = cli('midi', tmp_path / 'song.mid', '-o', tmp_path / 'd.json')
    assert d.returncode == 0, d.stderr
    assert json.loads((tmp_path / 'd.json').read_text(encoding='utf-8')) == resonant.midi_score(SONG)
    assert json.loads(cli('midi', tmp_path / 'song.mid').stdout) == resonant.midi_score(SONG)
    # and the Python session loads it
    assert resonant.Session().load_score(tmp_path / 'song.mid').events == resonant.midi_score(SONG)['events']
