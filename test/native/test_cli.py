"""The command line (docs/native.md, step 8): `resonant render`, the Python package's, writes the bytes resonant-render
writes, with its options:

    npm run runtime && uv run pytest test/native/test_cli.py
"""
import json
import os
import sys

import pytest

import renders as R

PY = R.ROOT / 'build-native' / 'python'
pytestmark = [pytest.mark.side_by_side, pytest.mark.skipif(not (PY / 'resonant' / 'cli.py').exists() or not R.EXE.exists(),
                                reason='needs the Python module and resonant-render: uv sync && npm run runtime')]


def threads(args):
    """how many a command will use: all of them, unless it says or renders nothing"""
    return 1 if args[0] == 'pieces' else args[args.index('--threads') + 1] if '--threads' in args else 0


def resonant(*args, cwd=None):
    env = dict(os.environ, PYTHONPATH=str(PY))
    return R.run(sys.executable, '-m', 'resonant', *args, threads=threads(args), encoding='utf-8', env=env, cwd=cwd or R.ROOT)


def native(*args):
    return R.run(R.EXE, *args, threads=threads(args))


def files(d):
    return {f.name: f.read_bytes() for f in sorted(d.glob('*.wav'))}


@pytest.mark.parametrize('bits', [32, 24, 16])
@pytest.mark.parametrize('name', sorted(R.SCORES))
def test_same_bytes_as_resonant_render(name, bits, tmp_path):
    # at 16 and 24 bits, what the files hold: less of it, on a thread each
    score, one = (dict(R.SCORES[name], seconds=2), ()) if bits == 32 else (dict(R.SCORES[name], seconds=1), ('--threads', 1))
    (tmp_path / 'score.json').write_text(json.dumps(score), encoding='utf-8')
    a = resonant('render', tmp_path / 'score.json', '-o', tmp_path / 'a.wav', '--stems', tmp_path / 'as', '--bits', bits, *one)
    assert a.returncode == 0, a.stderr
    assert 'rendered in' in a.stderr
    b = native(tmp_path / 'score.json', tmp_path / 'b.wav', '--stems', tmp_path / 'bs', '--bits', bits, *one)
    assert b.returncode == 0, b.stderr
    assert (tmp_path / 'a.wav').read_bytes() == (tmp_path / 'b.wav').read_bytes(), f'{name}: the mix differs ({bits} bits)'
    assert files(tmp_path / 'as') == files(tmp_path / 'bs'), f'{name}: the stems differ ({bits} bits)'


def test_options(tmp_path):
    """--seconds, --rate, --seed, --bits and --backend (the score's own, replaced); -o's
    default: the score's name"""
    score = dict(R.SCORES['groove'], seconds=1.5, rate=44100, seed=7)
    (tmp_path / 'set.json').write_text(json.dumps(score), encoding='utf-8')
    (tmp_path / 'opts.json').write_text(json.dumps(R.SCORES['groove']), encoding='utf-8')
    a = resonant('render', tmp_path / 'set.json')   # -o: set.wav beside it
    b = resonant('render', tmp_path / 'opts.json', '-o', tmp_path / 'opts.wav', '--seconds', 1.5, '--rate', 44100, '--seed', 7)
    assert a.returncode == 0 and b.returncode == 0, a.stderr + b.stderr
    assert (tmp_path / 'set.wav').read_bytes() == (tmp_path / 'opts.wav').read_bytes()
    c = resonant('render', tmp_path / 'set.json', '-o', tmp_path / 'p16.wav', '--bits', 16)
    d = native(tmp_path / 'set.json', tmp_path / 'n16.wav', '--bits', 16)
    assert c.returncode == 0 and d.returncode == 0
    assert (tmp_path / 'p16.wav').read_bytes() == (tmp_path / 'n16.wav').read_bytes()
    assert resonant('render', tmp_path / 'set.json', '--pcm16').returncode == 2   # gone: --bits 16
    e = resonant('render', tmp_path / 'set.json', '-o', tmp_path / 'gpu.wav', '--backend', 'gpu')
    if e.returncode == 1 and 'no GPU' in e.stderr:
        pytest.skip('no GPU: ' + e.stderr.strip())
    f = native(tmp_path / 'set.json', tmp_path / 'ngpu.wav', '--backend', 'gpu')
    assert e.returncode == 0 and f.returncode == 0, e.stderr + f.stderr
    assert (tmp_path / 'gpu.wav').read_bytes() == (tmp_path / 'ngpu.wav').read_bytes()


def test_pieces():
    r = resonant('pieces', '--controls')
    assert r.returncode == 0, r.stderr
    assert r.stdout.startswith('kick ') and '\nguitar ' in r.stdout and 'tension' in r.stdout
    # what each control does, its ends and its options' names: the kick's tuning in Hz, its port in inches
    assert 'from about 35 to 38 Hz' in r.stdout and '0 slack, low .. 1 tight, high' in r.stdout and '4 (4″)' in r.stdout
    # the same as JSON, every control described, at the value each piece starts at (the floor tom is a 16″)
    r = resonant('pieces', '--json')
    assert r.returncode == 0, r.stderr
    kit = {p['id']: p for p in json.loads(r.stdout)}
    for p in kit.values():
        for c in p['controls']:
            assert c['label'] and len(c['about']) > 20, (p['id'], c['id'])
            assert c['kind'] != 'choice' or len(c['option_labels']) == len(c['options']), (p['id'], c['id'])
    floor = {c['id']: c for c in kit['floor']['controls']}
    assert floor['size']['value'] == 16 and floor['size']['default'] == 12 and 'note' in kit['bass']['gestures']


def test_errors(tmp_path):
    r = resonant('render', tmp_path / 'missing.json')
    assert r.returncode == 1 and r.stderr.startswith('resonant: ')
    (tmp_path / 'bad.json').write_text(json.dumps({'events': [R.hit(0, 'nothing')]}), encoding='utf-8')
    r = resonant('render', tmp_path / 'bad.json')
    assert r.returncode == 1 and "no piece 'nothing'" in r.stderr
    for deep in (300, 200000):   # the engine's limit, then Python's own
        (tmp_path / 'deep.json').write_text('{"events": ' + '[' * deep + ']' * deep + '}', encoding='utf-8')
        r = resonant('render', tmp_path / 'deep.json')
        assert r.returncode == 1 and r.stderr.startswith('resonant: ') and 'nested too deeply' in r.stderr, r.stderr
    r = resonant('render', tmp_path / 'bad.json', '--threads', -1)
    assert r.returncode == 1 and 'threads: 0' in r.stderr
    r = resonant('render', tmp_path / 'bad.json', '--seed', 2**32)
    assert r.returncode == 1 and 'seed is a whole number' in r.stderr
    score = {'seconds': 0.2, 'seed': 3_000_000_000, 'events': [R.hit(0, 'snare'), R.hit(0.1, 'snare')]}   # (past a Windows long)
    (tmp_path / 'seed.json').write_text(json.dumps(score), encoding='utf-8')
    r = resonant('render', tmp_path / 'seed.json', '-o', tmp_path / 'a.wav')
    assert r.returncode == 0, r.stderr
    assert native(tmp_path / 'seed.json', tmp_path / 'b.wav').returncode == 0
    assert (tmp_path / 'a.wav').read_bytes() == (tmp_path / 'b.wav').read_bytes()
    r = resonant('render', tmp_path / 'bad.json', '--bits', 8)
    assert r.returncode == 2   # argparse: not one of 16, 24, 32
