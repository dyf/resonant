"""The music notation (runtime/src/notation.cpp, docs/notation.md): what it plays, its standard spelling, its mistakes.

    npm run runtime && uv run pytest test/native/test_notation.py
"""
import json
import os
import random
import subprocess
import sys

import numpy as np
import pytest

import renders as R
from together import cores, rendered, session

PY = R.ROOT / 'build-native' / 'python'
pytestmark = [pytest.mark.side_by_side, pytest.mark.skipif(not (PY / 'resonant' / 'picture.py').exists() or not R.EXE.exists(),
                                reason='needs the Python module and resonant-render: uv sync && npm run runtime')]
PASSAGES = sorted((R.ROOT / 'examples' / 'passages').glob('*.txt'))


def song(*lines, bar='4/4 120'):
    return '\n'.join(['resonant 2', f'bar {bar}', *lines]) + '\n'


def events(*lines, bar='4/4 120', piece=None):
    import resonant
    out = resonant.notation_score(song(*lines, bar=bar))['events']
    return [e for e in out if piece in (None, e['piece'])]


def standard(*lines, bar='4/4 120'):
    """the bar's lines in the standard spelling"""
    import resonant
    return resonant.standard_notation(song(*lines, bar=bar)).splitlines()[2:]


def test_strokes_and_time():
    """beats between bars, a beat's steps even, tenths for velocities, ms late and early"""
    e = events('snare Xg | x.5 | 7+12 | . 7-5')
    assert [(round(x['t'], 6), x['vel']) for x in e] == [(0, 1), (0.25, 0.3), (0.5, 0.7), (round(0.5 + 1 / 3, 6), 0.5), (1.012, 0.7), (1.745, 0.7)]
    assert [x['t'] for x in events('kick 7 | 7 | 7 | 7 | 7 | 7', bar='6/8 180')] == pytest.approx([0, 1 / 3, 2 / 3, 1, 4 / 3, 5 / 3])
    side, exact = events('snare 6@side | 7@-0.3,0.1-5 | . | .')
    assert side['where'] == [0.88, 0.2] and exact['u'] == [-0.3, 0.1] and exact['t'] == pytest.approx(0.495)
    assert [(round(x['t'], 3), x['vel']) for x in events('snare . | {3-28 X} | . | .')] == [(0.472, 0.3), (0.5, 1)]


def test_bars():
    """tempos and metres carry on, a bar can be played again, and a song can begin late"""
    import resonant
    s = resonant.notation_score('resonant 2\nstart 0.5\nset snare tension=0.7\nbar 2/4 120 "a" x2\nkick X | .\n'
                                'set snare tension=0.4\nset master volume=0.5\nbar 60\nkick X | .\nbar 1/4\nkick X\n')
    assert [e['t'] for e in s['events'] if 'gesture' in e] == [0.5, 1.5, 2.5, 4.5]
    assert s['kit']['snare'] == {'tension': 0.7} and s['seconds'] == 5.5 + 2
    assert [(e['t'], e['set']) for e in s['events'] if 'set' in e] == [(2.5, {'tension': 0.4}), (2.5, {'vol': 0.5})]


def test_strings():
    def short(x):
        return (round(x['t'], 6), x['gesture'], x.get('on'), x.get('pitch', x.get('frets')), x.get('vel'))
    assert [short(x) for x in events('bass E1! - . F#2 | Bb1 | -+0^1 | .+20'.replace('+0', ''))] == [
        (0, 'note', True, 28, 1), (0.25, 'note', False, 28, None), (0.375, 'note', True, 42, 0.8), (0.5, 'note', False, 42, None),
        (0.5, 'note', True, 34, 0.8), (1, 'bend', None, None, None), (1.52, 'note', False, 34, None)]
    em = [0, 2, 2, 0, 0, 0]
    g = events('guitar (Em) - ux . | u(Em):6 | . | .')
    assert [short(x) for x in g] == [(0, 'chord', True, em, 0.8), (0.25, 'chord', False, None, None), (0.25, 'chord', True, em, 0.7),
                                     (0.5, 'chord', True, em, 0.6), (1, 'chord', False, None, None)]
    assert g[2]['mute'] and g[2]['up'] and g[3]['up'] and 'up' not in g[0]
    named = events('guitar C4@G | . | . | .')[0]
    assert (named['s'], named['fret']) == (3, 5)


def test_joined_notes_stay_on_their_string():
    """a hammer-on, a slide and a pull-off: the pitch moves on the string that rings, with no new pluck"""
    import resonant
    e = events('guitar G3@D | /C4 | hA3 | .')
    assert [(x.get('on'), x['pitch'], x.get('from'), x.get('slide')) for x in e] == [
        (True, 55, None, None), (True, 60, 55, True), (False, 55, None, None), (True, 57, 60, None), (False, 60, None, None), (False, 57, None, None)]
    text = 'resonant 2\nset guitar drive=0\nbar 4/4 120\nguitar G3@D | /C4 | hA3 | .\n'
    s = session().load_score(resonant.notation_score(text))
    x = rendered(s, stems=True).stems['guitar']
    for t, hz in ((0.15, 196.0), (0.75, 261.6), (1.2, 220.0)):   # each held note's pitch, from its spectrum's lowest strong peak
        part = x[int(t * 48000):int((t + 0.25) * 48000)] * np.hanning(12000)
        f, m = np.fft.rfftfreq(1 << 17, 1 / 48000), np.abs(np.fft.rfft(part, 1 << 17))
        near = (f > hz * 0.8) & (f < hz * 1.25)
        assert abs(f[near][np.argmax(m[near])] / hz - 1) < 0.012, f'{hz} Hz at {t} s'
    seen = rendered(s, seconds=1.6, observe={'guitar': [0.4, 0.95, 1.4]}).observations
    assert [[int(f) for f, _ in o.strings][2] for o in seen] == [5, 10, 7], 'all on the D string'


def test_pedal_and_choke():
    p = events('pedal 80 | f+4 - . | 0 | .')
    assert [(round(x['t'], 4), x['gesture'], x.get('value', x.get('down'))) for x in p] == [
        (0, 'pedal', 0.8), (0.504, 'foot', True), (round(0.5 + 1 / 3, 4), 'foot', False), (1, 'pedal', 0)]
    c = events('crash X | . choke | - | .')
    assert [(x['t'], x['gesture'], x.get('on')) for x in c] == [(0, 'strike', None), (0.75, 'press', True), (1.5, 'press', False)]


def test_one_spelling():
    """the same music typed in different ways is written in one"""
    assert standard('snare x.x. | X | . | .') == standard('snare 7 7 | X... | .. | .') == ['snare 7 7 | X | . | .']
    assert standard('bass Bb1:8 - - - | - . | . | .') == standard('bass A#1 - | - . | . . | .') == ['bass A#1 | - . | . | .']
    assert standard('guitar (Em) | . | . | .') == ['guitar (0-2-2-0-0-0) | . | . | .']
    assert standard('snare {X 3-28} | . | . | .', 'kick X | . | . | .') == ['kick X | . | . | .', 'snare {3-28 X} | . | . | .']
    two = standard('guitar E2 | - | . | .', 'guitar E4 | - | . | .')
    assert two == standard('guitar {E4 E2} | - | . | .') == ['guitar {E2 E4} | - | . | .'], 'voices that move together are one'
    assert standard('snare 7+40 . | . | . | .') != standard('snare . 7 . . . | . | . | .'), 'late is not the same as later'
    assert standard('bass E1 | - - -^1 | -^1 | -^0') == ['bass E1 | - . -^1'.replace('.', '-') + ' | - | -^0'], 'a bend already there is not said again'


@pytest.mark.parametrize('path', PASSAGES, ids=lambda p: p.stem)
def test_passages(path):
    """they play, every note sounds, and the standard spelling is stable and plays the same events"""
    import resonant
    text = path.read_text(encoding='utf-8')
    once, score = resonant.standard_notation(text), resonant.notation_score(text)
    assert resonant.standard_notation(once) == once
    assert resonant.notation_score(once) == score
    s = session().load_score(path)
    for p, cells in {'hihat': 40, 'crash': 36, 'ride': 36, 'snare': 6}.items():   # coarse: that they sound, not how
        if p in s.kit:
            s.kit[p]['gridSize'] = {'cpu': cells}
    r = rendered(s, stems=True)
    assert np.isfinite(r.mix).all() and np.abs(r.mix).max() > 0.01
    assert not {p: v['silent'] for p, v in r.levels().items() if v.get('silent')}


def written(rng):
    """A random text, well formed: every kind of line and step, by a player who counts."""
    ms = lambda: rng.choice(['', '', '', f'+{rng.randint(1, 9)}', f'-{rng.randint(1, 9)}'])
    vel = lambda: rng.choice(['', '!', f':{rng.randint(1, 10)}'])
    bar = lambda: rng.choice([4, 4, 3, 7])
    lines, beats = ['resonant 2'], 0
    if rng.random() < 0.3:
        lines.append(f'start {rng.randint(1, 99) / 100}')
    ringing = {}
    for b in range(rng.randint(1, 5)):
        if rng.random() < 0.2:
            lines.append(f'set snare tension={rng.randint(0, 10) / 10}')
        beats = bar() if b == 0 or rng.random() < 0.3 else beats
        lines.append(f'bar {beats}/{4 if beats != 7 else 8} {rng.randint(60, 180)}' + (' x2' if rng.random() < 0.1 and not any(ringing.values()) else ''))
        again = lines[-1].endswith('x2')
        for name in ('kick', 'snare', 'crash', 'pedal', 'bass', 'guitar', 'guitar'):
            key = name + str(sum(x.split()[0] == name for x in lines[lines.index(next(x for x in reversed(lines) if x.startswith('bar'))):]))
            if rng.random() < 0.3:
                ringing[key] = None
                if name == 'guitar':
                    ringing['guitar1'] = None
                    break
                continue
            on, cells = ringing.get(key), []
            for q in range(beats):
                steps = []
                for _ in range(rng.choice([1, 1, 2, 3, 4, 5])):
                    r = rng.random()
                    if name in ('bass', 'guitar'):
                        lo, hi = (28, 60) if name == 'bass' else (40, 80)
                        note = lambda p: ['C', 'C#', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'Ab', 'A', 'Bb', 'B'][p % 12] + str(p // 12 - 1)
                        if on and r < 0.3:
                            steps.append(rng.choice(['-', '-', '-', f'-^{rng.randint(-2, 2)}{ms()}', f'-~0.{rng.randint(0, 5)}{ms()}']))
                        elif on and on != 'more' and r < 0.4:
                            on = max(lo, min(hi, on + rng.choice([-3, -2, -1, 1, 2, 3])))
                            to = rng.choice('h/') + note(on) + ms()
                            steps.append(to if not steps or not steps[-1].endswith(note(on)) else '-')
                        elif r < 0.6:
                            on = rng.randint(lo + 5, hi - 5)
                            steps.append(note(on) + vel() + rng.choice(['', '', '^1', '~0.2']) + ms())
                        elif name == 'guitar' and r < 0.7:
                            on = 'more'
                            steps.append(rng.choice(['(Em)', 'u(G)', '(x-x-7-9-10-8)', '{E3 G4+3}', '{B3:5 E2!-4}']) + '')
                        elif r < 0.75:
                            on = None
                            steps.append('.')
                        else:
                            on = None
                            steps.append('.')
                    elif name == 'pedal':
                        if on and r < 0.5: steps.append('-')
                        elif r < 0.3: on = True; steps.append('f' + ms())
                        elif r < 0.5: on = None; steps.append(str(rng.randint(0, 100)) + ms())
                        else: on = None; steps.append('.')
                    elif name == 'crash' and r < 0.1: on = True; steps.append('choke' + ms())
                    elif on and r < 0.5: steps.append('-')
                    else:
                        on = None
                        steps.append(rng.choice(['.', '.', 'x', 'X', 'g', '5' + ms(), '7@0.1,-0.2' + ms(), '{4-20 8}'] + (['6@side' + ms(), '4z' + ms(), '3z@rim'] if name == 'snare' else [])))
                cells.append(' '.join(steps))
            lines.append(f'{name} ' + ' | '.join(cells))
            ringing[key] = None if again else on
            if again and on: lines[-1] = lines[-1].rsplit('|', 1)[0] + '| .'
    return '\n'.join(lines) + '\n'


def test_random_texts():
    """any text that reads is stable in the standard spelling and plays the same; most of what the writer above makes reads"""
    import resonant
    rng, read, why = random.Random(5), 0, {}
    for _ in range(1500):
        text = written(rng)
        try:
            score = resonant.notation_score(text)
        except ValueError as e:   # (a note hammered to itself, or a bend before what it follows: ms are picked blindly)
            why[str(e).split(': ', 1)[-1][-60:]] = text
            continue
        read += 1
        once = resonant.standard_notation(text)
        assert resonant.standard_notation(once) == once, text
        assert resonant.notation_score(once) == score, text
        resonant._resonant.check_score(json.dumps(score))
        held = {}
        for e in score['events']:   # whatever is played is let go
            if e.get('gesture') in ('note', 'chord', 'press'):
                k = (e['piece'], e['gesture'], e.get('pitch'))
                held[k] = held.get(k, 0) + (1 if e['on'] else -1)
        assert not any(v for k, v in held.items()), (text, held)
    assert read > 900, (read, list(why)[:8])


def test_broken_texts():
    """a text spoiled anywhere is read or refused with its line, never a crash"""
    import resonant
    rng = random.Random(9)
    sources = [p.read_text(encoding='utf-8') for p in PASSAGES]
    refused = 0
    for _ in range(4000):
        t = list(rng.choice(sources))
        for _ in range(rng.randint(1, 3)):
            i = rng.randrange(len(t))
            t[i:i + rng.choice([0, 1, 1, 5])] = rng.choice(['', '|', '{', '}', '-', '+', '@', '(', ')', '^', '~', 'x', '9', '\n', ' ', '.', '"', ':', '\0', 'é', '99999999999'])
        try:
            once = resonant.standard_notation(''.join(t))
            assert resonant.standard_notation(once) == once
        except ValueError as e:
            refused += 1
            assert 'line ' in str(e) or 'it has no bars' in str(e) or 'needs more than' in str(e) or 'scratch' in str(e) or 'the last set' in str(e) or ', bar ' in str(e), e
    assert refused > 1000


@pytest.mark.parametrize('lines, why', [
    (['snare x | x | x'], 'line 3: snare has 3 beats, and the bar 4'),
    (['snare x | x | x | y'], "line 3: snare, beat 4, is 'y': a stroke is x, X"),
    (['snare x | | x | x'], 'line 3: snare, beat 2, has no steps'),
    (['snare - | x | x | x'], 'nothing does (nothing is .)'),
    (['snare 7@bell | . | . | .'], "the snare has no spot 'bell': it takes side, rim, or a place"),
    (['snare 7@2,0 | . | . | .'], 'has no spot'),
    (['hihat choke | . | . | .'], 'only the crash and the ride are choked'),
    (['bass H1 | . | . | .'], 'a step is a note (E1, F#2)'),
    (['bass C0 | . | . | .'], "the bass's notes go from 28 to 63 (this is 12)"),
    (['bass hE1 | . | . | .'], 'a note is hammered (h) or slid to (/) from a single note still ringing'),
    (['bass E1 hE1 | . | . | .'], 'it is the note already ringing'),
    (['bass E1+400 . | . | . | .'], 'rings no time at all'),
    (['bass E1:11 | . | . | .'], 'a velocity (:) is a number from 1 to 10'),
    (['bass E1:5! | . | . | .'], 'it says the same thing twice'),
    (['guitar E2@G | . | . | .'], 'that note is not on the G string'),
    (['guitar (Zz) | . | . | .'], 'no such chord'),
    (['guitar x | . | . | .'], 'on the strings of a chord or note, and no chord or note'),
    (['guitar E3 | . | . | .', 'guitar E3 | - | . | .'], 'that note is still ringing on another line'),
    (['guitar (Em) | - | . | .', 'guitar . | (G) | . | .'], 'one is still held on another line'),
    (['pedal 101 | . | . | .'], "the pedal's place is a number from 0 to 100"),
    (['flute x | . | . | .'], "line 3: there is no 'flute': a line begins with a piece"),
    (['set snare tension=0.5', 'kick X | . | . | .'], 'line 4: set goes before a bar'),
    (['bar 4/5'], 'a metre is beats in the bar'),
    (['bar 5'], 'a tempo is 10 to 1000'),
])
def test_mistakes(lines, why):
    with pytest.raises(ValueError) as e:
        events(*lines)
    assert why in str(e.value)


def test_header_mistakes():
    import resonant
    for text, why in (('resonant 3\nbar 4/4 100\n', "line 1: the first line is the notation's version: resonant 2"),
                      ('resonant 2\n', 'it has no bars'), ('resonant 2\nbar 4/4\n', 'line 2: the first bar says its metre and tempo'),
                      ('resonant 2\nkick X\n', 'comes before the first bar'), ('resonant 2\nset snare tensoin=1\nbar 4/4 100\n', "line 2: snare has no setting 'tensoin'")):
        with pytest.raises(ValueError) as e:
            resonant.notation_score(text)
        assert why in str(e.value)


def test_command_and_renderer(tmp_path):
    """resonant notation writes the standard spelling, and resonant-render plays a text as Python does"""
    import resonant
    src = PASSAGES[0]
    env = {**os.environ, 'PYTHONPATH': str(PY)}
    with cores(1):
        run = subprocess.run([sys.executable, '-m', 'resonant', 'notation', str(src), '-o', str(tmp_path / 'a.txt')], capture_output=True, text=True, env=env)
    assert run.returncode == 0, run.stderr
    assert (tmp_path / 'a.txt').read_text(encoding='utf-8') == resonant.standard_notation(src.read_text(encoding='utf-8'))
    (tmp_path / 's.txt').write_text(song('kick X | . | . | .', bar='4/4 240'), encoding='utf-8')
    with cores(1):
        run = subprocess.run([str(R.EXE), str(tmp_path / 's.txt'), str(tmp_path / 's.wav'), '--threads', '1'], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    r = rendered(session().load_score(tmp_path / 's.txt'))
    resonant.write_wav(tmp_path / 'p.wav', r.mix, r.rate)
    assert (tmp_path / 's.wav').read_bytes() == (tmp_path / 'p.wav').read_bytes()


def test_named_chords():
    """the named chords are the chords they say"""
    tones = {'Em': {4, 7, 11}, 'G': {7, 11, 2}, 'D': {2, 6, 9}, 'C': {0, 4, 7}, 'A7': {9, 1, 4, 7}, 'Am7': {9, 0, 4, 7},
             'D9': {2, 6, 9, 0, 4}, 'E9': {4, 8, 11, 2, 6}, 'A9': {9, 1, 4, 7, 11}}
    for name, want in tones.items():
        shape = events(f'guitar ({name}) | . | . | .')[0]['frets']
        assert {(o + f) % 12 for o, f in zip([40, 45, 50, 55, 59, 64], shape) if f is not None} == want, name


def test_the_text_itself():
    """load_score takes the text as well as its file, indented or not"""
    import resonant
    s = resonant.Session().load_score("""resonant 2
        bar 4/4 120 x2
        kick X | . | X | .
        hihat X7 | X7 | X7 | X7""")
    assert [e['t'] for e in s.events if e['piece'] == 'kick'] == [0, 1, 2, 3] and len(s.events) == 20
    assert resonant.Session().load_score('{"events":\n[{"t": 1, "piece": "kick", "gesture": "strike", "vel": 1}]}').events[0]['t'] == 1


def test_version_1_still_plays():
    """The same music in both versions, but for the reverb effect version 1 had, which is left out and said so."""
    import resonant
    music = 'set snare tension=0.6\nbar 4/4 120\nkick X | . | X | .\nsnare . | X | . | X\n'
    now = 'resonant 2\nset master volume=0.5\n' + music
    with pytest.warns(UserWarning, match="line 2: the master's room is left out"):
        old = resonant.notation_score('resonant 1\nset master volume=0.5 room=0.2\n' + music)
    assert old == resonant.notation_score(now)
    with pytest.warns(UserWarning, match='left out'):
        assert resonant.standard_notation('resonant 1\nset master room=0.2\n' + music).startswith('resonant 2\nset snare tension=0.6\n')
    with pytest.raises(ValueError, match="the master has no setting 'room'"):   # (not in version 2)
        resonant.notation_score('resonant 2\nset master room=0.2\n' + music)
    with pytest.raises(ValueError, match='the room came with version 2 of the notation'):
        resonant.notation_score('resonant 1\nset room length=12\n' + music)
