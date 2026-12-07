"""The WebGPU and WebAssembly backends, generated from the same instrument definitions, must produce the same sound."""
import pytest

UI = {'tension': 0.6, 'damp': 0.3, 'wash': 0.0, 'shape': 'round'}
HIT = dict(w=1.2, amp=0.8, durS=6, startS=0)
FINGER = [{'k': 40}, {'k': 40, 'finger': None, 'rub': 0.7}, {'k': 40}]   # finger position filled in per grid


def scenario(instrument, G, R, ui, tol, early=None):
    c = G / 2
    batches = [dict(b) for b in FINGER]
    batches[1]['finger'] = [c - 4, c + 2]
    return dict(instrument=instrument, G=G, R=R, ui=ui, mic=0.3, batches=batches,
                hits=[dict(x=c + 5.3, y=c - 3.1, **HIT)], tol=tol, early=early)


CASES = {
    'drum-round': scenario('drum', 64, 28, UI, 1e-4),
    'drum-heart': scenario('drum', 64, 28, {**UI, 'shape': 'heart'}, 1e-4),
    'drum-star-small': scenario('drum', 32, 14, {**UI, 'shape': 'star'}, 1e-4),
    'cymbal-clean': scenario('cymbal', 64, 25.6, UI, 1e-3),
    # The crash is chaotic: rounding differences between GPU and CPU grow exponentially. These cases must
    # match tightly over the first 40 samples (catches real bugs) and loosely over the whole run.
    'cymbal-crash': scenario('cymbal', 64, 25.6, {**UI, 'wash': 1.0}, 1e-2, early=1e-3),
    'cymbal-crash-small': scenario('cymbal', 28, 12, {**UI, 'wash': 1.0}, 1e-2, early=1e-3),
    # the snare's wires come off the head and slap back: contact, so a looser match over the whole run
    'snare': scenario('snare', 64, 28, {**UI, 'snares': 1, 'wires': 0.5}, 1e-2, early=1e-4),
    'snare-loose-small': scenario('snare', 32, 14, {**UI, 'snares': 1, 'wires': 0.0}, 1e-2, early=1e-4),
    'snare-off': scenario('snare', 64, 28, {**UI, 'snares': 0}, 1e-4),
}
# a control moved while it rings: the ramped parameter glides through the batches the same way on both
CASES['drum-retuned'] = scenario('drum', 64, 28, UI, 1e-4)
CASES['drum-retuned']['batches'] = [{'k': 300}, {'k': 700, 'ui': {'tension': 0.3}}, {'k': 500}, {'k': 400, 'ui': {'tension': 0.75}}, {'k': 600}]
CASES['cymbal-retuned'] = scenario('cymbal', 28, 12, UI, 1e-3)
CASES['cymbal-retuned']['batches'] = [{'k': 200}, {'k': 900, 'ui': {'tension': 0.2}}, {'k': 600}]
# the hi-hat: two plates, contact between facing cells, the rod (actuator) carrying the top one
def hihat(G, R, ui, pedal_from, pedal_to, tol, hit=True):
    OPEN, PRESS, MM = 9 * 0.14, 1.5 * 0.14, 0.14
    z = lambda p: OPEN - p * (OPEN + PRESS)
    c = G / 2
    batches = [{'k': 40}, {'k': 40, 'act': {'T': z(pedal_to), 'w': 1256.6}}, {'k': 40}]
    return dict(instrument='hihat', G=G, R=R, ui=ui, mic=0.05, batches=batches, act={'z': z(pedal_from), 'v': 0, 'T': z(pedal_from), 'w': 0},
                hits=[dict(x=G * 0.08, y=c + 0.5, w=1.2, amp=0.8, durS=6, startS=0)] if hit else [], tol=tol, early=None)


HH = {'tension': 0.6, 'damp': 0.3, 'wash': 0.0}
CASES['hihat-open-hit'] = hihat(32, 15.5, HH, 0, 0, 1e-3)
CASES['hihat-big-chick-crash'] = hihat(120, 58.125, {**HH, 'wash': 1.0}, 0.9, 1, 1e-2, hit=True)
CASES['hihat-closed-hit'] = hihat(32, 15.5, HH, 1, 1, 1e-3)
CASES['hihat-chick'] = hihat(32, 15.5, HH, 0, 1, 1e-3, hit=False)
CASES['hihat-chick-crash'] = hihat(32, 15.5, {**HH, 'wash': 1.0}, 0.9, 1, 1e-2, hit=True)

# the same kernels without subgroup operations (their workgroup sums take another path)
for name in ['cymbal-crash', 'hihat-chick-crash']:
    CASES[name + '-no-subgroups'] = {**CASES[name], 'subgroups': False}

# the step count changes mid-ring (as thickness does on the page): the GPU's retime pass must match the CPU's
# (with the crash on, this also checks that both restart the SAV variable the same way when the strength changes)
for name, wash in [('cymbal-retime', 0.0), ('cymbal-retime-crash', 1.0)]:
    sc = scenario('cymbal', 28, 12, {**UI, 'wash': wash}, 1e-3)
    sc['batches'] = [{'k': 40}, {'k': 40, 'K': 3}, {'k': 40, 'K': 6}, {'k': 40, 'K': 4}]
    CASES[name] = sc


@pytest.mark.parametrize('name', CASES)
def test_gpu_matches_cpu(page, server, name):
    sc = CASES[name]
    page.goto(f'{server}/dist/test/harness.html')
    page.wait_for_function('window.harnessReady === true')
    r = page.evaluate('sc => runBoth(sc)', sc)
    assert not page.errors, page.errors
    g, c = r['gpu'], r['cpu']
    assert len(g) == len(c) == sum(b['k'] for b in sc['batches'])
    peak = max(abs(v) for v in c)
    assert peak > 0, 'the scenario should make sound'
    err = max(abs(a - b) for a, b in zip(g, c))
    if sc['early']:
        early = max(abs(a - b) for a, b in zip(g[:40], c[:40]))
        assert early <= sc['early'] * peak, f'{name}: first 40 samples differ by {early:.3g} vs peak {peak:.3g}'
    assert err <= sc['tol'] * peak, f'{name}: max difference {err:.3g} vs peak {peak:.3g} on {r["gpuName"]}'


# the kit: several instruments in the one kernel (wgsl-kit.js), side by side; each must match its own CPU run.
# A voice joining mid-run rebuilds the kit and moves the others' state, which must carry on unbroken.
KITS = {
    'drum-cymbal-hihat': [CASES['drum-round'], CASES['cymbal-clean'], CASES['hihat-chick']],
    'snare-hihat-crash': [CASES['snare'], CASES['hihat-open-hit'], CASES['cymbal-crash-small']],
    'join-mid-run': [CASES['drum-star-small'], {**CASES['hihat-open-hit'], 'join': 1}, {**CASES['cymbal-retime'], 'join': 2}],
    'crash-and-chick': [CASES['cymbal-crash-small'], CASES['hihat-chick-crash']],
}


@pytest.mark.parametrize('name', KITS)
def test_kit_matches_cpu(page, server, name):
    scs = KITS[name]
    page.goto(f'{server}/dist/test/harness.html')
    page.wait_for_function('window.harnessReady === true')
    rs = page.evaluate('scs => runKit(scs)', scs)
    assert not page.errors, page.errors
    for sc, r in zip(scs, rs):
        g, c = r['gpu'], r['cpu']
        assert len(g) == len(c) == sum(b['k'] for b in sc['batches'])
        peak = max(abs(v) for v in c)
        assert peak > 0
        err = max(abs(a - b) for a, b in zip(g, c))
        if sc['early']:
            assert max(abs(a - b) for a, b in zip(g[:40], c[:40])) <= sc['early'] * peak
        assert err <= sc['tol'] * peak, f'{name}/{sc["instrument"]}: max difference {err:.3g} vs peak {peak:.3g}'
