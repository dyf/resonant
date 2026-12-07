"""The kick's and toms' modal engine on the GPU (src/kick/wgsl.js) against the CPU's (KickEngine): one assembly (src/parts/drum2.js) compiled twice."""
import pytest

KICK = {'tension': 0.4, 'damp': 0.3, 'hard': 0.55, 'reso': 0.2, 'port': 0}
TOM = {'size': 12, 'tension': 0.45, 'damp': 0.25, 'hard': 0.8, 'reso': 0.1}
CASES = {
    'kick': dict(inst='kick', ui=KICK, batches=[{'k': 300, 'stroke': {'at': 5, 'v': 3.5}}, {'k': 700}, {'k': 1000}]),
    'kick-port-buried': dict(inst='kick', ui={**KICK, 'port': 6}, batches=[{'k': 500, 'stroke': {'at': 0, 'v': 2.8, 'hold': 40}}, {'k': 800, 'release': 300}, {'k': 700}]),
    'tom-retuned': dict(inst='tom', ui=TOM, batches=[{'k': 600, 'stroke': {'at': 10, 'v': 5}}, {'k': 600}, {'k': 600, 'retune': {'tension': 0.6}}, {'k': 400, 'stroke': {'at': 100, 'v': 2}}]),
    # the close mic, strokes landing at different places (each turns the modes' frame and the mic with it)
    'tom-close-landings': dict(inst='tom', ui=TOM, outside={'front': 0, 'top': 1}, batches=[
        {'k': 700, 'stroke': {'at': 3, 'v': 5, 'where': [0.7, 1.2]}}, {'k': 700, 'stroke': {'at': 200, 'v': 4, 'where': [0.1, -2.0]}}, {'k': 800}]),
    'floor-tom': dict(inst='tom', ui={**TOM, 'size': 16}, batches=[{'k': 1500, 'stroke': {'at': 0, 'v': 5}}, {'k': 1500}]),
}


@pytest.mark.parametrize('name', CASES)
def test_modal_gpu_matches_cpu(page, server, name):
    page.goto(f'{server}/dist/test/harness.html')
    page.wait_for_function('window.harnessReady === true')
    r = page.evaluate('sc => runModalBoth(sc)', CASES[name])
    assert not page.errors, page.errors
    for mic in ('inside', 'front'):
        g, c = r['gpu'][mic], r['cpu'][mic]
        assert len(g) == len(c) == sum(b['k'] for b in CASES[name]['batches'])
        peak = max(abs(v) for v in c)
        assert peak > 0
        err = max(abs(a - b) for a, b in zip(g, c))
        # the front mic is the faces' volume acceleration: a second difference of sums over every mode, where
        # float32 rounding (summed in another order on each engine) leaves a noise floor near 1e-3 of the loudest
        # sound in the shell; a buried stroke, whose front is quiet, shows it most (still 30 dB down)
        assert err <= (2e-3 if mic == 'inside' else 4e-2) * peak, f'{name} {mic}: max difference {err:.3g} vs peak {peak:.3g} ({r["M"]} modes, {r["NC"]} air modes)'


def test_tom_in_the_kit_kernel(page, server):
    """A tom among the kit's workgroups (beside the snare) still matches the CPU."""
    from test_gpu_matches_cpu import CASES as GRID
    sc = {**CASES['tom-retuned'], 'with': GRID['snare']}
    sc['batches'] = [b for b in sc['batches'] if 'retune' not in b]
    page.goto(f'{server}/dist/test/harness.html')
    page.wait_for_function('window.harnessReady === true')
    r = page.evaluate('sc => runModalInKit(sc)', sc)
    assert not page.errors, page.errors
    g, c = r['gpu'], r['cpu']
    assert len(g) == len(c) and len(r['grid']) == len(c)
    peak = max(abs(v) for v in c)
    err = max(abs(a - b) for a, b in zip(g, c))
    assert peak > 0 and err <= 2e-3 * peak, f'max difference {err:.3g} vs peak {peak:.3g}'
    assert max(abs(v) for v in r['grid']) > 0
