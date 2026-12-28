"""The command line (docs/native.md, step 8): rendering scores on the native build.

    resonant render score.json|song.txt|song.mid [-o out.wav] [--backend cpu|gpu] [--stems dir] [--rate 48000] [--seconds s]
                               [--seed n] [--bits 16|24|32] [--threads n] [--spectrogram out.png]
    resonant midi song.mid [-o score.json]   the score a MIDI file plays (the page's MIDI mapping)
    resonant notation song.txt|score.json|song.mid [-o out.txt] [--score] [--tempo bpm] [--metre 3/4]   a text in the notation in
                               its standard spelling (or as a score, JSON), or a score's or MIDI file's times written in bars
    resonant compare truth.txt guess.txt [--tolerance 50] [--json]   how far a guessed score is from the true one
    resonant songs -o dir [--count 10] [--first 1] [--seed 1] [--style blues] [--seconds 20-60] [--audio] [--stems] [--quick]
                               [--rate 48000] [--bits 16|24|32] [--threads n] [--variety]   songs made from a seed, with their audio
    resonant pieces [--controls | --json]   the kit's pieces, their instruments, gestures and controls (what each does)

The WAV files are byte for byte resonant-render's (float32, or PCM with --bits 16 or 24). Messages go to stderr;
errors exit with 1.
"""
import argparse
import json
import os
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from . import Session, __version__, _is_notation, compare_scores, instruments, midi_score, notation_score, pieces, songs, standard_notation, write_notation, write_wav


def _render(a) -> int:
    s = Session(rate=a.rate, backend=a.backend, seed=a.seed, threads=a.threads).load_score(a.score)
    if a.seconds is not None:
        s.seconds = a.seconds
    if s.left_out:
        print(f'warning: {s.left_out} notes left out: nothing in the kit plays them', file=sys.stderr)
    t0 = time.perf_counter()
    try:
        r = s.render(stems=a.stems is not None or a.spectrogram is not None)
    except RuntimeError as e:   # no GPU, the engine failed
        print(f'resonant: {e}', file=sys.stderr)
        return 1
    wall = time.perf_counter() - t0
    out = Path(a.out) if a.out else Path(a.score).with_suffix('.wav')
    write_wav(out, r.mix, r.rate, a.bits)
    print(f'{out}: {r.seconds:.2f} s rendered in {wall:.2f} s ({r.seconds / wall:.1f}x real time, '
          f'{r.threads} thread{"s" if r.threads != 1 else ""})', file=sys.stderr)
    if a.stems is not None:
        d = Path(a.stems)
        d.mkdir(parents=True, exist_ok=True)
        for p, x in r.stems.items():
            write_wav(d / f'{p}.wav', x, r.rate, a.bits)
        print(f'stems in {d}: {", ".join(r.stems)}', file=sys.stderr)
    if a.spectrogram is not None:
        r.spectrogram(a.spectrogram)
        print(f'spectrogram in {a.spectrogram}; levels (dB, 0 is full scale):', file=sys.stderr)
        for p, v in r.levels().items():
            silent = v.get('silent')
            print(f"  {p:8s} loud {v['loud']:6.1f}  peak {v['peak']:6.1f}"
                  + (f'  no sound at {", ".join(f"{t:g}" for t in silent)} s' if silent else ''), file=sys.stderr)
    if r.unders:
        print(f'warning: {r.unders} GPU batches came late', file=sys.stderr)
    return 0


def _midi(a) -> int:
    text = json.dumps(midi_score(Path(a.midi).read_bytes()), indent=1)
    if a.out:
        Path(a.out).write_text(text + '\n', encoding='utf-8')
        print(f'{a.out}: the score of {a.midi}', file=sys.stderr)
    else:
        print(text)
    return 0


def _notation(a) -> int:
    data = Path(a.text).read_bytes()
    text = '' if data[:4] == b'MThd' else data.decode('utf-8')
    if _is_notation(text):
        if a.tempo is not None or a.metre is not None:
            raise ValueError('--tempo and --metre are for a score or MIDI file: a text in the notation says its own')
    else:
        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter('always')
            text = write_notation(a.text, a.tempo, a.metre)
        for w in said:
            print(f'warning: {w.message}', file=sys.stderr)
    out = json.dumps(notation_score(text), indent=1) + '\n' if a.score else standard_notation(text)
    if a.out:
        Path(a.out).write_text(out, encoding='utf-8', newline='\n')
    else:
        print(out, end='')
    return 0


def _compare(a) -> int:
    c = compare_scores(a.truth, a.guess, a.tolerance / 1000)
    if a.json:
        print(json.dumps({'distance': c.distance, 'f': c.f, 'precision': c.precision, 'recall': c.recall,
                          'pieces': c.pieces(), 'confusions': c.confusions()}, indent=1))
        return 0
    print(f'distance {c.distance:.3f} (0: the same, 1: nothing in common)')
    print(f'{len(c.pairs)} sounds found, {len(c.missed)} missed, {len(c.extra)} extra (within {a.tolerance:g} ms)')
    for p, v in c.pieces().items():
        print(f"  {p:8s} found {v['found']:4d}  missed {v['missed']:4d}  extra {v['extra']:4d}"
              + (f"  off by {v['off']:.1f} ms ({abs(v['late']):.1f} {'late' if v['late'] >= 0 else 'early'} on average)" if v['found'] else '')
              + (f", strength by {v['vel']:.2f}" if v['vel'] is not None else ''))
    for what, n in c.confusions().items():
        print(f'  heard as something else: {what}, {n} time{"s" if n != 1 else ""}')
    return 0


QUICK = {'snare': 6, 'hihat': 48, 'crash': 48, 'ride': 48}   # the page's grids


def _songs(a) -> int:
    lo, dash, hi = a.seconds.partition('-')
    try:
        seconds = (float(lo), float(hi if dash else lo))
    except ValueError:
        raise ValueError(f'--seconds is a length or from-to (20-60), not {a.seconds!r}') from None
    if a.count < 1 or a.first < 0 or a.threads < 0:
        raise ValueError('--count is 1 or more, --first and --threads 0 or more')
    made = {n: songs.song(a.seed, n, a.style, seconds) for n in range(a.first, a.first + a.count)}
    d = Path(a.out)
    d.mkdir(parents=True, exist_ok=True)
    index = d / 'songs.jsonl'   # a line a song: those there already stay, unless made again
    about = {e['file']: e for e in map(json.loads, index.read_text(encoding='utf-8').splitlines())} if index.exists() else {}
    for n, m in made.items():
        (d / f'{n:06d}.txt').write_text(m.text, encoding='utf-8', newline='\n')
        about[f'{n:06d}.txt'] = {'file': f'{n:06d}.txt', 'seed': a.seed, 'number': n, **m.about}
    index.write_text(''.join(json.dumps(e) + '\n' for _, e in sorted(about.items())), encoding='utf-8', newline='\n')
    print(f'{len(made)} songs in {d}', file=sys.stderr)
    if a.variety:
        print(json.dumps(songs.variety(list(made.values())), indent=1))
    if a.audio or a.stems:   # songs side by side: less waiting than one song's pieces side by side
        cores = a.threads or os.cpu_count() or 1
        at_once = min(cores, len(made))

        def render(n: int) -> float:
            s = Session(rate=a.rate, threads=max(1, cores // at_once)).load_score(made[n].text)
            for p in set(s.kit) & set(QUICK) if a.quick else ():
                s.add(p, gridSize={'cpu': QUICK[p]})
            r = s.render(stems=a.stems)
            write_wav(d / f'{n:06d}.wav', r.mix, r.rate, a.bits)
            if a.stems:
                (d / f'{n:06d}').mkdir(exist_ok=True)
                for p, x in r.stems.items():
                    write_wav(d / f'{n:06d}' / f'{p}.wav', x, r.rate, a.bits)
            return r.seconds
        t0, sound = time.perf_counter(), 0.0
        with ThreadPoolExecutor(at_once) as ex:
            for k, f in enumerate(as_completed([ex.submit(render, n) for n in made]), 1):
                sound += f.result()
                print(f'{k} of {len(made)} rendered: {sound:.0f} s of sound in {time.perf_counter() - t0:.0f} s', file=sys.stderr)
    return 0


def _pieces(a) -> int:
    if hasattr(sys.stdout, 'reconfigure'):   # the labels' ″ and the like: a pipe on Windows is cp1252 otherwise
        sys.stdout.reconfigure(encoding='utf-8')
    insts = {i['id']: i for i in instruments()}
    if a.json:   # every piece with its instrument's gestures and controls, and the values it starts at
        out = []
        for p in pieces():
            i = insts.get(p['instrument'], {})
            controls = [dict(c, value=p['preset'].get(c['id'], c['default'])) for c in i.get('controls', [])]
            out.append({**{k: p[k] for k in ('id', 'name', 'instrument')}, 'gestures': i.get('gestures', []),
                        'controls': controls})
        print(json.dumps(out, indent=1, ensure_ascii=False))
        return 0
    for p in pieces():
        i = insts.get(p['instrument'], {})
        print(f"{p['id']:8s} {p['name']} ({p['instrument']}): {', '.join(i.get('gestures', []))}")
        if a.controls:
            for c in i.get('controls', []):
                lo, hi = c['ends']
                if c['kind'] == 'choice':
                    fmt = lambda v: f'{v:g}' if isinstance(v, float) else str(v)
                    rng = ' | '.join(f'{fmt(v)} ({l})' if fmt(v).lower() != l.lower() else fmt(v)
                                     for v, l in zip(c['options'], c['option_labels']))
                elif c['kind'] == 'slider':
                    rng = f"{c['min']:g} {lo} .. {c['max']:g} {hi}"
                else:
                    rng = hi
                default = p['preset'].get(c['id'], c['default'])
                print(f"    {c['id']:8s} {c['label']}: {rng}" + (f'; default {default:g}' if isinstance(default, float)
                                                                 else f'; default {default}' if default is not None else ''))
                print(f"             {c['about']}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog='resonant', description='The resonant engine, natively (docs/headless.md).')
    ap.add_argument('--version', action='version', version=f'resonant {__version__}')
    sub = ap.add_subparsers(dest='command', required=True)
    r = sub.add_parser('render', help='render a score to a WAV file')
    r.add_argument('score', help='the score (JSON, docs/headless.md), a text in the notation, or a MIDI file')
    r.add_argument('-o', '--out', help='the WAV file (default: the score\'s name, .wav)')
    r.add_argument('--backend', choices=['cpu', 'gpu'], help='every piece\'s backend (default: the score\'s)')
    r.add_argument('--stems', metavar='DIR', help='also one mono WAV per piece, before its level and pan')
    r.add_argument('--spectrogram', metavar='PNG', help='also a picture of the sound, a strip a piece, and their levels')
    r.add_argument('--rate', type=float, help='samples a second (default: the score\'s, else 48000)')
    r.add_argument('--seconds', type=float, help='the length (default: the score\'s, else its last event and a tail)')
    r.add_argument('--seed', type=int, help='the random seed (default: the score\'s, else 1)')
    r.add_argument('--bits', type=int, choices=[16, 24, 32], default=32, help='32: float (default); 16, 24: PCM')
    r.add_argument('--threads', type=int, default=0, help='threads simulating the voices (default 0: one per hardware thread)')
    r.set_defaults(run=_render)
    m = sub.add_parser('midi', help='a MIDI file as a score (JSON)')
    m.add_argument('midi', help='the MIDI file')
    m.add_argument('-o', '--out', help='the score\'s file (default: stdout)')
    m.set_defaults(run=_midi)
    n = sub.add_parser('notation', help='a text in the music notation, in its standard spelling (docs/notation.md)')
    n.add_argument('text', help='the text; or a score (JSON) or MIDI file, to write in the notation')
    n.add_argument('--tempo', type=float, metavar='BPM', help='a score\'s tempo (default: a MIDI file\'s own, or found from when things are played)')
    n.add_argument('--metre', help='a score\'s metre, such as 3/4 (default: a MIDI file\'s own, or found: 4/4 or 3/4)')
    n.add_argument('-o', '--out', help='the file to write (default: stdout)')
    n.add_argument('--score', action='store_true', help='as the score it plays (JSON) instead')
    n.set_defaults(run=_notation)
    c = sub.add_parser('compare', help='how far a guessed score is from the true one (docs/notation.md)')
    c.add_argument('truth', help='the true score: JSON, a text in the notation, or a MIDI file')
    c.add_argument('guess', help='the guessed one')
    c.add_argument('--tolerance', type=float, default=50, metavar='MS', help='how far apart in time two sounds can be and be the same (default 50)')
    c.add_argument('--json', action='store_true', help='as JSON')
    c.set_defaults(run=_compare)
    g = sub.add_parser('songs', help='make songs from a seed, with their audio, to train on (docs/songs.md)')
    g.add_argument('-o', '--out', metavar='DIR', required=True, help='where they go: 000001.txt, .wav, a folder of stems; songs.jsonl says what each is')
    g.add_argument('--count', type=int, default=10, help='how many (default 10)')
    g.add_argument('--first', type=int, default=1, metavar='N', help='the first one\'s number (default 1): the same seed and number is the same song')
    g.add_argument('--seed', type=int, default=1, help='the seed (default 1)')
    g.add_argument('--style', help='only from this song of the library (default: any): ' + ', '.join(sorted(p.stem for p in songs.LIBRARY.glob('*.txt'))))
    g.add_argument('--seconds', default='20-60', help='about how long, from-to (default 20-60)')
    g.add_argument('--audio', action='store_true', help='also a WAV file of each')
    g.add_argument('--stems', action='store_true', help='also a WAV file a piece, before its level and pan (and the mix)')
    g.add_argument('--quick', action='store_true', help='on the grids the page plays live: about four times as fast, the snare and cymbals a little duller')
    g.add_argument('--rate', type=float, help='the audio\'s samples a second (default 48000)')
    g.add_argument('--bits', type=int, choices=[16, 24, 32], default=16, help='16 (default), 24: PCM; 32: float')
    g.add_argument('--threads', type=int, default=0, help='threads to render with (default 0: one per hardware thread)')
    g.add_argument('--variety', action='store_true', help='say how varied they are, as JSON: styles, tempos, ways of playing, how alike the closest are')
    g.set_defaults(run=_songs)
    p = sub.add_parser('pieces', help='list the kit\'s pieces')
    p.add_argument('--controls', action='store_true', help='with their controls: range, default and what each does')
    p.add_argument('--json', action='store_true', help='everything as JSON: gestures, and controls with their values')
    p.set_defaults(run=_pieces)
    a = ap.parse_args(argv)
    try:
        return a.run(a)
    except (OSError, ValueError) as e:
        print(f'resonant: {e}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
