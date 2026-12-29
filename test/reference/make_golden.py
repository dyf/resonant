"""
Regenerate the golden recordings in test/golden/ from the NumPy reference.
Scenario settings (grid, UI values, hits, mic) are defined here; the physical
parameters come from the engine's own controls (its test build, through node:
npm run runtime) so the tests also catch changes to the UI-to-physics mapping.

    uv run python test/reference/make_golden.py
"""
import json
import pathlib
import re
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import reference  # noqa: E402
import stick  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
FS = 48000
UI = {'tension': 0.4, 'damp': 0.3, 'wash': 0.0, 'shape': 'round'}
CYMBAL = {'size': 18, 'tension': 0.6, 'damp': 0.0, 'hard': 1.0}

SCENARIOS = [
    dict(name='drum-round-64', instrument='drum', G=64, R=28, ui=UI, samples=480,
         hits=[dict(x=40.3, y=27.1, w=1.6, amp=0.5, durS=12, startS=0)], mic=(25, 41)),
    dict(name='drum-square-48', instrument='drum', G=48, R=21, ui={**UI, 'shape': 'square', 'tension': 0.8}, samples=480,
         hits=[dict(x=20.2, y=30.4, w=0.9, amp=0.8, durS=4, startS=0), dict(x=30.0, y=18.0, w=1.2, amp=0.4, durS=8, startS=150)],
         mic=(17, 31)),
    dict(name='cymbal-clean-64', instrument='cymbal', G=64, R=27.5, ui={**CYMBAL, 'shape': 'ride', 'wash': 0.0}, samples=160,
         hits=[dict(x=42.0, y=28.0, w=0.7, amp=1.0, durS=12000, startS=0)], mic=(24, 42)),
    # stretching as it bends, a full stroke and a second one on the moving plate (200 samples: from 210 on the engine
    # lets go of the first of the lows' last faint tail, 50 dB down, which the reference keeps)
    dict(name='cymbal-crash-28', instrument='cymbal', G=28, R=11.0, ui={**CYMBAL, 'shape': 'crash', 'wash': 1.0}, samples=200, tolerance=1e-3,
         hits=[dict(x=19.5, y=12.0, w=0.7, amp=1.0, durS=12000, startS=0), dict(x=9.0, y=17.0, w=0.7, amp=0.6, durS=12000, startS=110)], mic=(9, 18)),
]


def spots():
    """How the plates are hammered: the engine's table of x, y, height (runtime/src/hammered.cpp)."""
    n = r'(-?[\d.]+)'
    table = re.findall(rf'\{{{n}, {n}, {n}\}}', (ROOT / 'runtime' / 'src' / 'hammered.cpp').read_text(encoding='utf-8'))
    assert len(table) == 260
    return [[float(v) for v in row] for row in table]


def engine_params(sc):
    """Physical parameters from the engine's controls, and (for the cymbal) what else the reference needs."""
    K = {'drum': 1, 'cymbal': 6}[sc['instrument']]
    code = (f"const {{GRIDS}} = await import('{(ROOT / 'test' / 'grids.js').as_uri()}');"
            f"const s = GRIDS['{sc['instrument']}'], ui = {json.dumps(sc['ui'])};"
            f"console.log(JSON.stringify({{params: s.setParams(ui, {FS}, {K}, {sc['R']}),"
            f"values: Object.fromEntries(s.physics.map((p) => [p.id, p.value[s.shapes.indexOf(ui.shape)]]))}}));")
    out = json.loads(subprocess.check_output(['node', '--input-type=module', '-e', code], text=True))
    more = {'stick': stick.STICK, 'spots': spots(), 'shape_values': out['values']} if sc['instrument'] == 'cymbal' else {}
    return {'K': K, 'params': out['params'], **more}


def main():
    out_dir = ROOT / 'test' / 'golden'
    out_dir.mkdir(exist_ok=True)
    for sc in SCENARIOS:
        sc = dict(sc)
        sc.update(engine_params(sc))
        row, col = sc.pop('mic')
        sc['mic'] = row * sc['G'] + col
        sc['shape'], sc['fs'] = sc['ui'].get('shape', 'round'), FS
        samples, cells = reference.run(sc)
        for k in ('stick', 'spots', 'shape_values'): sc.pop(k, None)   # (only the reference reads them)
        assert np.all(np.isfinite(samples)), sc['name']
        sc.update(cells=cells, expected=[float(v) for v in samples])
        (out_dir / f"{sc['name']}.json").write_text(json.dumps(sc))
        print(f"{sc['name']}: {cells} cells, {len(samples)} samples, peak {np.abs(samples).max():.4g}")


if __name__ == '__main__':
    main()
