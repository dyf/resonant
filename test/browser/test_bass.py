"""The bass (src/parts/strings.js) on the GPU against the CPU: one assembly compiled twice."""
import pytest

CASES = {
    # a pluck, a fret change while it rings (a hammer-on), a damped string, two strings plucked in one batch
    'notes': dict(batches=[
        {'k': 900, 'ev': [{'kind': 'pluck', 's': 0, 'at': 10, 'force': 5}]},
        {'k': 900, 'ev': [{'kind': 'fret', 's': 0, 'fret': 5, 'at': 300}]},
        {'k': 900, 'ev': [{'kind': 'fret', 's': 2, 'fret': 7, 'at': 0}, {'kind': 'pluck', 's': 2, 'at': 0, 'force': 3, 'angle': 0.3},
                          {'kind': 'pluck', 's': 3, 'at': 450, 'force': 4, 'x': 0.05, 'width': 0.002, 'time': 0.003}]},
        {'k': 900, 'ev': [{'kind': 'damp', 's': 0, 'rate': 40, 'at': 100}]},
        {'k': 900}]),
}


@pytest.mark.parametrize('name', CASES)
@pytest.mark.parametrize('in_kit', [False, True])
def test_bass_gpu_matches_cpu(page, server, name, in_kit):
    page.goto(f'{server}/dist/test/harness.html')
    page.wait_for_function('window.harnessReady === true')
    r = page.evaluate('sc => runBassBoth(sc)', {**CASES[name], 'inKit': in_kit})
    assert not page.errors, page.errors
    g, c = r['gpu'], r['cpu']
    assert len(g) == len(c) == sum(b['k'] for b in CASES[name]['batches'])
    peak = max(abs(v) for v in c)
    assert peak > 0.05
    err = max(abs(a - b) for a, b in zip(g, c))
    assert err <= 1e-3 * peak, f'max difference {err:.3g} vs peak {peak:.3g} ({r["M"]} modes)'
