"""The command line (docs/native.md, step 8): bin/render.js's options on the native build.

    resonant render score.json|song.mid [-o out.wav] [--backend cpu|gpu] [--stems dir] [--rate 48000] [--seconds s]
                               [--seed n] [--pcm16 | --bits 16|24|32] [--threads n]
    resonant midi song.mid [-o score.json]   the score a MIDI file plays (the page's MIDI mapping)
    resonant pieces            the kit's pieces, their instruments, gestures and controls

The WAV files are byte for byte resonant-render's (float32, or PCM with --pcm16 or --bits). Messages go to stderr;
errors exit with 1.
"""
import argparse
import json
import sys
import time
from pathlib import Path

from . import Session, _resonant, instruments, midi_score, pieces


def _load(path) -> dict:
    """a score from its JSON, or from a MIDI file"""
    data = Path(path).read_bytes()
    return midi_score(data) if data[:4] == b'MThd' else json.loads(data.decode('utf-8'))


def _render(a) -> int:
    score = _load(a.score)
    if a.seconds is not None:
        score['seconds'] = a.seconds
    s = Session(rate=a.rate, backend=a.backend, seed=a.seed, threads=a.threads).load_score(score)
    bits = 16 if a.pcm16 else a.bits
    t0 = time.perf_counter()
    try:
        res = s.render(stems=a.stems is not None)
        mix, stems = res if a.stems is not None else (res, {})
    except RuntimeError as e:   # no GPU, the engine failed
        print(f'resonant: {e}', file=sys.stderr)
        return 1
    wall = time.perf_counter() - t0
    rate = int(s.last['rate'])
    out = Path(a.out) if a.out else Path(a.score).with_suffix('.wav')
    out.write_bytes(_resonant.wav_bytes([mix[0], mix[1]], rate, bits))
    secs = mix.shape[1] / rate
    print(f'{out}: {secs:.2f} s rendered in {wall:.2f} s ({secs / wall:.1f}x real time, '
          f'{s.last["threads"]} thread{"s" if s.last["threads"] != 1 else ""})', file=sys.stderr)
    if a.stems is not None:
        d = Path(a.stems)
        d.mkdir(parents=True, exist_ok=True)
        for p, x in stems.items():
            (d / f'{p}.wav').write_bytes(_resonant.wav_bytes([x], rate, bits))
        print(f'stems in {d}: {", ".join(stems)}', file=sys.stderr)
    if s.last['unders']:
        print(f'warning: {s.last["unders"]} GPU batches came late', file=sys.stderr)
    return 0


def _midi(a) -> int:
    text = json.dumps(midi_score(Path(a.midi).read_bytes()), indent=1)
    if a.out:
        Path(a.out).write_text(text + '\n', encoding='utf-8')
        print(f'{a.out}: the score of {a.midi}', file=sys.stderr)
    else:
        print(text)
    return 0


def _pieces(a) -> int:
    insts = {i['id']: i for i in instruments()}
    for p in pieces():
        i = insts.get(p['instrument'], {})
        print(f"{p['id']:8s} {p['name']} ({p['instrument']}): {', '.join(i.get('gestures', []))}")
        if a.controls:
            for c in i.get('controls', []):
                rng = f"{c['min']:g}..{c['max']:g}" if c['kind'] != 'choice' else ' | '.join(map(str, c['options']))
                print(f"    {c['id']:12s} {c['kind']:8s} {rng}  (default {c['default']})")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog='resonant', description='The resonant engine, natively (docs/headless.md).')
    sub = ap.add_subparsers(dest='command', required=True)
    r = sub.add_parser('render', help='render a score to a WAV file')
    r.add_argument('score', help='the score (JSON, docs/headless.md), or a MIDI file')
    r.add_argument('-o', '--out', help='the WAV file (default: the score\'s name, .wav)')
    r.add_argument('--backend', choices=['cpu', 'gpu'], help='every piece\'s backend (default: the score\'s)')
    r.add_argument('--stems', metavar='DIR', help='also one mono WAV per piece, before its level and pan')
    r.add_argument('--rate', type=float, help='samples a second (default: the score\'s, else 48000)')
    r.add_argument('--seconds', type=float, help='the length (default: the score\'s, else its last event and a tail)')
    r.add_argument('--seed', type=int, help='the random seed (default: the score\'s, else 1)')
    fmt = r.add_mutually_exclusive_group()
    fmt.add_argument('--pcm16', action='store_true', help='16-bit PCM (as --bits 16)')
    fmt.add_argument('--bits', type=int, choices=[16, 24, 32], default=32, help='32: float (default); 16, 24: PCM')
    r.add_argument('--threads', type=int, default=0, help='threads simulating the voices (default 0: one per hardware thread)')
    r.set_defaults(run=_render)
    m = sub.add_parser('midi', help='a MIDI file as a score (JSON)')
    m.add_argument('midi', help='the MIDI file')
    m.add_argument('-o', '--out', help='the score\'s file (default: stdout)')
    m.set_defaults(run=_midi)
    p = sub.add_parser('pieces', help='list the kit\'s pieces')
    p.add_argument('--controls', action='store_true', help='with their controls')
    p.set_defaults(run=_pieces)
    a = ap.parse_args(argv)
    try:
        return a.run(a)
    except (OSError, ValueError) as e:
        print(f'resonant: {e}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
