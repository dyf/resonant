"""
Regenerate the golden recordings in test/golden/ from the NumPy reference.
Scenario settings (grid, UI values, hits, mic) are defined here; the physical
parameters come from the instruments' own setParams (via node) so the tests
also catch changes to the UI-to-physics mapping.

    python3 test/reference/make_golden.py
"""
import json
import pathlib
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import reference  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
FS = 48000
UI = {'tension': 0.4, 'damp': 0.3, 'wash': 0.0, 'shape': 'round'}

SCENARIOS = [
    dict(name='drum-round-64', instrument='drum', G=64, R=28, ui=UI, samples=480,
         hits=[dict(x=40.3, y=27.1, w=1.6, amp=0.5, durS=12, startS=0)], mic=(25, 41)),
    dict(name='drum-square-48', instrument='drum', G=48, R=21, ui={**UI, 'shape': 'square', 'tension': 0.8}, samples=480,
         hits=[dict(x=20.2, y=30.4, w=0.9, amp=0.8, durS=4, startS=0), dict(x=30.0, y=18.0, w=1.2, amp=0.4, durS=8, startS=150)],
         mic=(17, 31)),
    dict(name='cymbal-clean-64', instrument='cymbal', G=64, R=25.6, ui={**UI, 'tension': 0.6}, samples=160,
         hits=[dict(x=42.0, y=28.0, w=0.7, amp=1.5, durS=3, startS=0)], mic=(24, 42)),
    # The crash (von Karman coupling) is chaotic: rounding differences grow exponentially, so this
    # scenario is short and gets a looser tolerance.
    dict(name='cymbal-crash-28', instrument='cymbal', G=28, R=12, ui={**UI, 'tension': 0.6, 'wash': 1.0}, samples=120, tolerance=1e-3,
         hits=[dict(x=19.5, y=12.0, w=0.7, amp=0.5, durS=3, startS=0)], mic=(9, 18)),
]


def js_params(sc):
    """Physical parameters from the instrument definition, via node."""
    code = (f"const {{INSTRUMENTS}} = await import('{ROOT.as_uri()}/src/instruments/index.js');"
            f"const s = INSTRUMENTS['{sc['instrument']}'];"
            f"const p = s.setParams({json.dumps(sc['ui'])}, {FS}, s.stepsPerSample.cpu, {sc['R']});"
            f"console.log(JSON.stringify({{K: s.stepsPerSample.cpu, coupling: s.coupling?.kind ?? null, params: Object.fromEntries(s.params.map(n => [n, p[n]]))}}));")
    return json.loads(subprocess.check_output(['node', '--input-type=module', '-e', code], text=True))


def main():
    out_dir = ROOT / 'test' / 'golden'
    out_dir.mkdir(exist_ok=True)
    for sc in SCENARIOS:
        sc = dict(sc)
        sc.update(js_params(sc))
        row, col = sc.pop('mic')
        sc['mic'] = row * sc['G'] + col
        sc['shape'] = sc['ui'].get('shape', 'round')
        samples, cells = reference.run(sc)
        assert np.all(np.isfinite(samples)), sc['name']
        sc.update(cells=cells, expected=[float(v) for v in samples], fs=FS)
        (out_dir / f"{sc['name']}.json").write_text(json.dumps(sc))
        print(f"{sc['name']}: {cells} cells, {len(samples)} samples, peak {np.abs(samples).max():.4g}")


if __name__ == '__main__':
    main()
