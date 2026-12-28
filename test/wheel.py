"""An installed wheel, used as someone who installed it would (.github/workflows/release.yml): python test/wheel.py.

Needs only the environment the wheel is in: not pytest, not the build. It fails if `resonant` comes from this
repository and not from the environment.
"""
import importlib.metadata
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path

import numpy as np

import resonant

ROOT = Path(__file__).resolve().parent.parent
where = Path(resonant.__file__).resolve()
assert Path(sysconfig.get_path('platlib')).resolve() in where.parents, f'resonant is {where}, not the wheel'

dist = importlib.metadata.distribution('resonant')
assert dist.version == resonant.__version__, (dist.version, resonant.__version__)
licenses = {Path(str(f)).name for f in dist.files if 'licenses' in str(f)}
assert licenses == {'LICENSE', 'LICENSE.nanobind'}, licenses

# every piece sounds
s = resonant.Session(seed=1)
for i, p in enumerate(x['id'] for x in resonant.pieces()):
    if p in ('bass', 'piano'):
        s.note(p, pitch=40, at=0.02 * i)
    elif p == 'guitar':
        s.gesture(p, 'chord', on=True, frets=[0, 2, 2, 0, 0, 0], at=0.02 * i)
    else:
        s.strike(p, velocity=0.9, at=0.02 * i)
r = s.render(seconds=0.5, stems=True)
for p, x in r.stems.items():
    assert np.isfinite(x).all() and np.abs(x).max() > 1e-3, f'{p}: peak {np.abs(x).max()}'

# a mistake is a ValueError that says so (exceptions cross the module's edge)
try:
    resonant.Session().strike('cowbell', at=0)
except ValueError as e:
    assert 'cowbell' in str(e), e
else:
    raise AssertionError('no cowbell in the kit, and no error')

# the songs it makes others from came with it
assert resonant.standard_notation(resonant.songs.song(1, 1).text) and len(resonant.songs.library()) >= 14

# the command
exe = Path(sys.executable).parent / ('resonant.exe' if sys.platform == 'win32' else 'resonant')
with tempfile.TemporaryDirectory() as d:
    out = Path(d) / 'song.wav'
    subprocess.run([exe, 'render', ROOT / 'examples' / 'song.txt', '-o', out, '--seconds', '1',
                    '--spectrogram', Path(d) / 'song.png'], check=True, cwd=d)
    assert out.stat().st_size > 48000 * 2 * 4 and (Path(d) / 'song.png').stat().st_size > 1000

print(f'resonant {resonant.__version__} on Python {sys.version.split()[0]}, {sysconfig.get_platform()}: '
      f'{len(r.stems)} pieces sound, from {where.parent}')
