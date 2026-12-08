"""The string instruments (src/parts/strings.js: bass, guitar) on the GPU against the CPU: one assembly compiled twice."""
import pytest

CASES = {
    # a pluck, a fret change while it rings (a hammer-on), a damped string, two strings plucked in one batch
    'bass': dict(inst='bass', batches=[
        {'k': 900, 'ev': [{'kind': 'pluck', 's': 0, 'at': 10, 'force': 5}]},
        {'k': 900, 'ev': [{'kind': 'fret', 's': 0, 'fret': 5, 'at': 300}]},
        {'k': 900, 'ev': [{'kind': 'fret', 's': 2, 'fret': 7, 'at': 0}, {'kind': 'pluck', 's': 2, 'at': 0, 'force': 3, 'angle': 0.3},
                          {'kind': 'pluck', 's': 3, 'at': 450, 'force': 4, 'x': 0.05, 'width': 0.002, 'time': 0.003}]},
        {'k': 900, 'ev': [{'kind': 'damp', 's': 0, 'rate': 40, 'at': 100}]},
        {'k': 900}]),
    # a strummed chord (an E minor: two strings fretted, six plucked, 4 ms apart), palm-muted, then let go
    'guitar': dict(inst='guitar', batches=[
        {'k': 1200, 'ev': [{'kind': 'fret', 's': 1, 'fret': 2, 'at': 0}, {'kind': 'fret', 's': 2, 'fret': 2, 'at': 0}]
            + [{'kind': 'damp', 's': s, 'rate': 12, 'at': 192 * s} for s in range(6)]
            + [{'kind': 'pluck', 's': s, 'at': 192 * s, 'force': 1.4, 'x': 0.09, 'width': 0.002, 'time': 0.003, 'angle': 0.8} for s in range(6)]},
        {'k': 1200},
        {'k': 1200, 'ev': [{'kind': 'damp', 's': s, 'rate': 35, 'at': 600} for s in range(6)]},
        {'k': 600}]),
    # a hard vertical pluck that rattles on the frets, a bend with vibrato, a slide a fret per batch, a hammer-on
    'techniques': dict(inst='guitar', batches=[
        {'k': 1000, 'ev': [{'kind': 'fret', 's': 0, 'fret': 3, 'at': 0}, {'kind': 'pluck', 's': 0, 'at': 0, 'force': 5, 'x': 0.09, 'width': 0.002, 'time': 0.003, 'angle': 0.1},
                           {'kind': 'pluck', 's': 3, 'at': 200, 'force': 1, 'x': 0.09, 'width': 0.002, 'time': 0.003, 'angle': 0.8}]},
        {'k': 1000, 'ev': [{'kind': 'bend', 's': 3, 'semis': 2, 'vib': 0.4, 'at': 100}]},
        {'k': 400, 'ev': [{'kind': 'fret', 's': 0, 'fret': 4, 'at': 0}]},
        {'k': 400, 'ev': [{'kind': 'fret', 's': 0, 'fret': 5, 'at': 0}]},
        {'k': 1000, 'ev': [{'kind': 'fret', 's': 3, 'fret': 9, 'at': 300}, {'kind': 'bend', 's': 3, 'semis': 0, 'at': 500}]},
        {'k': 1000}]),
}


@pytest.mark.parametrize('name', CASES)
@pytest.mark.parametrize('in_kit', [False, True])
def test_strings_gpu_match_cpu(page, server, name, in_kit):
    page.goto(f'{server}/dist/test/harness.html')
    page.wait_for_function('window.harnessReady === true')
    r = page.evaluate('sc => runStringsBoth(sc)', {**CASES[name], 'inKit': in_kit})
    assert not page.errors, page.errors
    g, c = r['gpu'], r['cpu']
    assert len(g) == len(c) == sum(b['k'] for b in CASES[name]['batches'])
    peak = max(abs(v) for v in c)
    assert peak > 0.05
    err = max(abs(a - b) for a, b in zip(g, c))
    assert err <= 1e-3 * peak, f'max difference {err:.3g} vs peak {peak:.3g} ({r["M"]} modes)'
