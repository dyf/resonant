"""python -m fit fetch | list | run <name> [--tries N] [--seed N] [--workers N] [--out folder] | verdicts   (docs/fitting.md)"""
import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')   # before NumPy: the fits' processes are the parallel part


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog='python -m fit', description=__doc__)
    sub = ap.add_subparsers(dest='what', required=True)
    sub.add_parser('list', help='the fits there are')
    f = sub.add_parser('fetch', help='download the recordings the fits need')
    f.add_argument('names', nargs='*', help='fits, or `wires`: what the piano\'s strings are worked out from (all of them)')
    r = sub.add_parser('run', help='fit an instrument and write the report')
    r.add_argument('name')
    r.add_argument('--tries', type=int, default=6000)
    r.add_argument('--seed', type=int, default=1)
    r.add_argument('--sigma', type=float, default=0.12, help='how far round where it is now it looks first, as a share of each range')
    r.add_argument('--workers', type=int)
    r.add_argument('--out', type=Path)
    sub.add_parser('verdicts', help='test the loss on what a listener said of earlier clips')
    a = ap.parse_args(argv)
    from . import recordings
    from .all import FITS
    if a.what == 'verdicts':
        from . import verdicts
        return verdicts.main()
    if a.what == 'list':
        for n, d in FITS.items():
            print(f"{n}: {d.piece}, {len(d.params)} values, strokes {', '.join(s.name for s in d.strokes)}")
        return 0
    names = (a.names or [*FITS, 'wires']) if a.what == 'fetch' else [a.name]
    if unknown := [n for n in names if n not in FITS and not (a.what == 'fetch' and n == 'wires')]:
        print(f"no fit {', '.join(unknown)}: there are {', '.join(FITS)}", file=sys.stderr)
        return 2
    if a.what == 'fetch':
        from .piano_wires import RECORDINGS
        got = recordings.fetch(t for n in names for t in (RECORDINGS if n == 'wires' else (t for s in FITS[n].strokes for t in s.takes)))
        print(f"{len(got)} downloaded to {recordings.folder()}")
        return 0
    from . import fits, report
    t, last = time.time(), [0.0]

    def say(made, loss):
        if time.time() - last[0] > 15:
            last[0] = time.time()
            print(f'{time.time() - t:5.0f} s  {made:6d} tries  loss {loss:.3f}', flush=True)
    result = fits.run(FITS[a.name], a.tries, a.seed, a.workers, a.sigma, say=say)
    out = a.out or recordings.ROOT / 'fits' / a.name
    print(report.write(FITS[a.name], a.name, result, out))
    print(f'{time.time() - t:.0f} s; written to {out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
