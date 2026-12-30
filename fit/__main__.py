"""python -m fit fetch | list | run <name> [--tries N] [--seed N] [--workers N] [--out folder] | grids <name> | vary <name> | verdicts   (docs/fitting.md)"""
import argparse
import json
import os
import sys
import time
from dataclasses import replace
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
    r.add_argument('--only', help='the values to search for, by name and commas (fB,mount.1 or mount): the rest stay as they are, or as --start has them')
    r.add_argument('--start', type=Path, help='begin at another run\'s values.json, not at how it plays now')
    r.add_argument('--strokes', help='fit these alone, by name and commas (open): whether it can play them at all')
    r.add_argument('--notes', action='store_true', help='tune a cymbal: its shape and metal, by where the notes of a clean tap lie')
    r.add_argument('--full', action='store_true', help='search on the grid that is heard, not the coarser one (slow)')
    r.add_argument('--wide', type=int, metavar='N', help='N searches from all over the ranges on a rough grid, --tries each; the best three searched on in full')
    r.add_argument('--polish', type=int, default=600, help='with --wide: how many tries each of the best three gets')
    r.add_argument('--out', type=Path)
    g = sub.add_parser('grids', help='how near the recordings it is on other grids and engines, and clips of it')
    g.add_argument('name')
    g.add_argument('--values', type=Path, action='append', default=[], help='a run\'s values.json, beside how it plays now (more than one: again)')
    g.add_argument('--on', default='cpu:128,gpu:72', help='engines and grids: cpu:128,gpu:72')
    g.add_argument('--strokes', help='these alone, by name and commas')
    g.add_argument('--seconds', type=float, help='how long the clips are, over what is compared')
    g.add_argument('--out', type=Path)
    w = sub.add_parser('vary', help='what each value does on its own')
    w.add_argument('name')
    w.add_argument('--values', type=Path, help='a run\'s values.json, in place of how it plays now')
    w.add_argument('--strokes', help='these alone, by name and commas')
    w.add_argument('--only', help='these values, by name and commas')
    w.add_argument('--by', type=float, default=.1, help='how far, as a share of each range')
    w.add_argument('--workers', type=int)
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
    fit = FITS[a.name]
    if a.strokes:
        names = a.strokes.split(',')
        if lost := [n for n in names if n not in [s.name for s in fit.strokes]]:
            print(f"{a.name} has no stroke {', '.join(lost)}: there are {', '.join(s.name for s in fit.strokes)}", file=sys.stderr)
            return 2
        fit = fits.only(fit, names)
    if a.what == 'grids':
        out = a.out or recordings.ROOT / 'fits' / f'{a.name}-grids'
        on = [(e, int(n)) for e, _, n in (x.partition(':') for x in a.on.split(','))]
        print(report.grids(fit, a.name, {'now': None, **{p.parent.name: json.loads(p.read_text(encoding='utf-8'))['values'] for p in a.values}}, on, out, a.seconds))
        print(f'written to {out}')
        return 0
    if getattr(a, 'only', None):
        names = a.only.split(',')
        if lost := [n for n in names if not any(p.id == n or p.id.startswith((n + '.', n + ':')) for p in fit.params)]:
            print(f"{a.name} has no {', '.join(lost)}", file=sys.stderr)
            return 2
    if a.what == 'vary':
        base = json.loads(a.values.read_text(encoding='utf-8'))['values'] if a.values else None
        some = [p.id for p in fit.params if not a.only or any(p.id == n or p.id.startswith((n + '.', n + ':')) for n in names)]
        print(report.vary(fit, base, some, a.by, a.workers or max(1, (os.cpu_count() or 2) - 4)))
        return 0
    t, last = time.time(), [0.0]

    def say(made, loss, which=''):
        if time.time() - last[0] > 15:
            last[0] = time.time()
            print(f'{time.time() - t:5.0f} s  {made:6d} tries  loss {loss:.3f}  {which}'.rstrip(), flush=True)
    if a.full:
        fit = replace(fit, quick={})
    start = {**fit.start(), **{k: v for k, v in json.loads(a.start.read_text(encoding='utf-8'))['values'].items() if k in {p.id for p in fit.params}}} if a.start else None
    if a.only:
        some = [p.id for p in fit.params if any(p.id == n or p.id.startswith((n + '.', n + ':')) for n in names)]
        begin = start or fit.start()
        fit = fits.holding(fit, some, begin)
        start = {k: begin[k] for k in some}
    if a.notes:
        if not fit.notes:
            print(f'{a.name} has no notes to tune', file=sys.stderr)
            return 2
        begin = start or fit.start()
        fit = fits.tuning(fit, begin)
        start = {p.id: begin[p.id] for p in fit.params}
    out = a.out or recordings.ROOT / 'fits' / a.name
    if a.wide:
        result = fits.wide(fit, a.wide, a.tries, a.polish, seed=a.seed, workers=a.workers, start=start, say=say)
        for i, f in enumerate(result.pop('finalists')):   # (each as `grids --values` takes it)
            to = out / f'finalist-{i + 1}'
            to.mkdir(parents=True, exist_ok=True)
            (to / 'values.json').write_text(json.dumps(f, indent=1), encoding='utf-8')
            print(f"finalist {i + 1}: loss {f['loss']:.3f}, from search {f['search']}")
        fit = replace(fit, quick={})
    else:
        result = fits.run(fit, a.tries, a.seed, a.workers, a.sigma, start=start, say=say)
    print(report.write(fit, a.name, result, out))
    print(f'{time.time() - t:.0f} s; written to {out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
