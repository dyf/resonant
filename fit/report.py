"""What a fit comes to: its values against their ranges, numbers and spectrograms beside the recording's, and clips to
listen to, REAL and OURS in files of their own."""
import json
import subprocess
from pathlib import Path

import numpy as np

from .fits import OTHERS, Fit, judge as judge_of, level, pitch, without
from .flac import write_wav
from .loss import CYMBAL, NAMES, PLAIN, faults, notes
from .recordings import RECORDINGS, ROOT, SOURCES
from .sounds import FS

OCTAVES = (63, 125, 250, 500, 1000, 2000, 4000, 8000)


def fades(x: np.ndarray) -> list[float]:
    """seconds to fall 60 dB in each octave, from its first 20 dB; nan where it doesn't fall that far"""
    X, f = np.fft.rfft(x, 2 * len(x)), np.fft.rfftfreq(2 * len(x), 1 / FS)
    out = []
    for c in OCTAVES:
        b = np.fft.irfft(np.where((f >= c / 2**.5) & (f < c * 2**.5), X, 0))[:len(x)]
        e = np.cumsum((b**2)[::-1])[::-1]
        d = 10 * np.log10(e / max(e[0], 1e-30) + 1e-15)
        out.append(3 * float(np.argmax(d < -25) - np.argmax(d < -5)) / FS if d.min() < -25 else float('nan'))
    return out


def bands(x: np.ndarray) -> list[float]:
    """each octave's share of the sound's first 0.3 s, dB"""
    s = x[:int(.3 * FS)]
    P, f = np.abs(np.fft.rfft(s))**2, np.fft.rfftfreq(len(s), 1 / FS)
    q = np.array([P[(f >= c / 2**.5) & (f < c * 2**.5)].sum() for c in OCTAVES])
    return list(10 * np.log10(q / q.sum() + 1e-12))


def picture(sounds: list[np.ndarray]) -> bytes:
    """their spectrograms side by side, one time and pitch scale, each against its own loudest"""
    from resonant.picture import RAMP, RANGE, _bands, _png
    ramp = np.array([[int(c[i:i + 2], 16) for i in (0, 2, 4)] for c in RAMP], float)
    out = []
    for x in sounds:
        S = _bands(x, FS, 420, 460)
        k = np.clip((S - S.max()) / RANGE + 1, 0, 1) * (len(RAMP) - 1)
        i = np.minimum(k.astype(int), len(RAMP) - 2)
        out += [((1 - (k - i)[..., None]) * ramp[i] + (k - i)[..., None] * ramp[i + 1]).round().astype(np.uint8), np.full((460, 12, 3), 120, np.uint8)]
    return _png(np.ascontiguousarray(np.hstack(out[:-1])))


def clip(x: np.ndarray, peak: float) -> np.ndarray:
    """a stroke, twice, at a loudness that all of a set share"""
    x = x * peak
    x[-FS // 20:] *= np.linspace(1, 0, FS // 20)
    return np.r_[x, np.zeros(FS // 4), x]


HEADS = ' | '.join(PLAIN.get(n, n) for n in NAMES)


def tuned(ours: dict[str, np.ndarray], real: np.ndarray, heard: float) -> list[str]:
    """a cymbal's notes beside the recording's, in lines"""
    out = []
    for k, x in ours.items():
        r, o, near = notes(x, real, heard)
        out = out or [f"- REAL, its clearest notes, Hz: {' '.join(f'{f:.0f}' for f in r)}"]
        off = ', '.join(f"{a} to {b} Hz {f'{abs(m)} cents ' + ('high' if m < 0 else 'low') if m else 'in tune'}" if c > .5 else f'{a} to {b} Hz other notes' for a, b, m, c in near)
        out.append(f"- {k}: {' '.join(f'{f:.0f}' for f in o)} ({off})")
    return out


def vary(fit: Fit, values: dict[str, float] | None, some: list[str], by: float, workers: int) -> str:
    """What each value does on its own: its terms with that one moved down and up by a share of its range, all else as it is."""
    from concurrent.futures import ThreadPoolExecutor
    judge, base = judge_of(fit), {**fit.start(), **(values or {})}
    base = {p.id: base[p.id] for p in fit.params}
    jobs = [('as it is', base)] + [(f'{p.id} {base[p.id]:.4g} to {v:.4g}', {**base, p.id: v}) for p in fit.params if p.id in some for d in (-by, by)
                                 if (v := p.value(min(max(p.place(base[p.id]) + d, 0), 1))) != base[p.id]]
    L = []
    with ThreadPoolExecutor(workers) as ex:
        for s in fit.strokes:
            L += [f'## {s.name}', '', f'| | {HEADS} | loss |', '|---|' + '---|' * (len(NAMES) + 1)]
            for (k, _), x in zip(jobs, ex.map(lambda j: judge.compared(fit.play(s, j[1]), s), jobs)):
                t = judge.targets[s.name].terms(x)
                L.append(f"| {k} | {' | '.join(f'{t[n]:.2f}' for n in NAMES)} | {judge.targets[s.name](x):.2f} |")
            L.append('')
    return '\n'.join(L)


def grids(fit: Fit, name: str, values: dict[str, dict | None], on: list[tuple[str, int]], out: Path, seconds: float | None = None) -> str:
    """Each set of values (None: as it plays now) on each engine and grid: its terms, what is wrong with it, a clip and a picture
    beside the recording's. A stroke is played as the fit has it: its pedal, its microphone, where the stick lands."""
    out.mkdir(parents=True, exist_ok=True)
    judge, L = judge_of(fit), []
    for s in fit.strokes:
        n = seconds or s.heard
        sets = {f'{k}-{e}{g}': (v, (e, g)) for k, v in values.items() for e, g in on}
        play = {k: fit.play(s, v, n, on=o) for k, (v, o) in sets.items()}
        L += [f'## {s.name}', '', f'| | {HEADS} | loss | wrong |', '|---|' + '---|' * (len(NAMES) + 2)]
        for k, x in play.items():
            t = judge.targets[s.name].terms(y := judge.compared(x, s))
            L.append(f"| {k} | {' | '.join(f'{t[m]:.2f}' for m in NAMES)} | {judge.targets[s.name](y):.2f} | {', '.join(faults(t)) if fit.lone == CYMBAL else ''} |")
            if len(fit.hits) > 1 and s.gesture == 'strike':
                t = judge.over(s, sets[k][0], on=sets[k][1])
                L.append(f"| {k}, {len(OTHERS)} other hits | {' | '.join(f'{t[m]:.2f}' for m in NAMES)} | {np.array(list(t.values())) @ judge.targets[s.name].weights:.2f} | {', '.join(faults(t))} |")
        L += ['', *(tuned({k: judge.compared(x, s) for k, x in play.items()}, judge.real[s.name][0], s.heard) if fit.lone == CYMBAL and s.heard >= 1 else []), '']
        long = int(n * FS)
        heard = {k: np.r_[y, np.zeros(max(0, long - len(y)))] / 10**(level(y, .3) / 20) for k, x in {'REAL': judge.takes[s.name][0], **play}.items() for y in [judge._end(x, n)]}
        top = .9 / max(np.abs(x).max() for x in heard.values())
        for k, x in heard.items():
            write_wav(out / f'{name}-{s.name}-{k}.wav', clip(x.copy(), top))
        (out / f'{name}-{s.name}.png').write_bytes(picture(list(heard.values())))
    text = '\n'.join(L)
    (out / 'grids.md').write_text(text, encoding='utf-8', newline='\n')
    return text


def write(fit: Fit, name: str, result: dict, out: Path) -> str:
    """The report into `out`; its text."""
    out.mkdir(parents=True, exist_ok=True)
    judge = judge_of(fit)
    values, before = result['values'], result['start']['values']
    commit = subprocess.run(['git', '-C', str(ROOT), 'describe', '--always', '--dirty'], capture_output=True, text=True).stdout.strip()
    used = {t: RECORDINGS[t] for s in fit.strokes for t in s.takes}
    outside = [p.id for p in fit.params if not p.low * .999 <= before[p.id] <= p.high * 1.001 and not p.around]
    limits = [p.id for p in fit.params if p.at_limit(values[p.id])]
    note = ' name:<stroke> is one stroke\'s own.' if any(':' in p.id for p in fit.params) else ''
    (out / 'values.json').write_text(json.dumps({'fit': name, 'commit': commit, 'piece': fit.piece, 'settings': {**fit.settings, **fit.split(values)[1]}, 'physics': fit.physics(values),
                                                 'at_limit': limits, **result, 'recordings': used}, indent=1) + '\n', encoding='utf-8', newline='\n')
    L = [f'# {name}', '', f"Loss (with the note's and the strokes' relative loudness) {result['start']['loss']:.2f} as it plays now, {result['loss']:.2f} fitted; {result['evaluations']} tries, seed {result['seed']}, at {commit}.", '']
    if fit.quick:
        L += [f'The search played it with {fit.quick}; everything below is without.', '']
    L += [f'**At the end of their range, so not to be trusted: {", ".join(limits)}.**' if limits else 'No value is at an end of its range.', '',
          *([f'Outside its range as it plays now (the search began at the nearest end): {", ".join(outside)}.', ''] if outside else []),
          *([note.strip(), ''] if note else []), '| value | now | fitted | from | to | why that range |', '|---|---|---|---|---|---|']
    L += [f"| {p.id} | {before[p.id]:.4g} | {values[p.id]:.4g}{' (limit)' if p.id in limits else ''} | {p.low:.4g} | {p.high:.4g} | {p.why} |" for p in fit.params]
    row = lambda q: ' | '.join('-' if np.isnan(v) else f'{v:.{d}f}' for v, d in q)
    for s in fit.strokes:
        real = judge.real[s.name][:1] if s.gesture == 'release' else judge.real[s.name]
        pad = lambda x: np.r_[x, np.zeros(max(0, int(s.heard * FS) - len(x)))]
        ours = {'REAL': pad(real[0]), 'ANOTHER-TAKE': pad(real[1]) if len(real) > 1 else None, 'NOW': pad(judge._end(fit.play(s), s.heard)), 'OURS': pad(judge._end(fit.play(s, values), s.heard))}
        ours = {k: x for k, x in ours.items() if x is not None}
        L += ['', f'## {s.name}', '', f'| | {HEADS} | loss | note, Hz |', '|---|' + '---|' * (len(NAMES) + 2)]
        for k, x in ours.items():
            bare, judge.targets[s.name].background = judge.targets[s.name].background, judge.targets[s.name].background if k in ('NOW', 'OURS') else None
            t = judge.targets[s.name].terms(x := without(x, fit.others) if k in ('NOW', 'OURS') else x)
            L.append(f"| {k} | {row([(t[n], 2) for n in NAMES])} | {judge.targets[s.name](x):.2f} | {pitch(x, fit.between(s) or (fit.lowest(s), 2000)):.0f} |")
            judge.targets[s.name].background = bare
        if more := {k: e for k, v in (('NOW', None), ('OURS', values)) if (e := judge.extra(s, v))}:
            L += ['', '| against the recording | ' + ' | '.join(f"{n}, {'cents' if n == 'cents' else 'dB'}" for n in more['OURS']) + ' |', '|---|' + '---|' * len(more['OURS'])]
            L += [f"| {k} | {row([(v, 1) for v in e.values()])} |" for k, e in more.items()]
        if fit.lone == CYMBAL and s.heard >= 1:
            L += ['', *tuned({k: x for k, x in ours.items() if k != 'REAL'}, real[0], s.heard)]
        L += ['', '| octave, Hz | ' + ' | '.join(map(str, OCTAVES)) + ' |', '|---|' + '---|' * len(OCTAVES)]
        L += [f'| {k}, level dB | {row([(v, 0) for v in bands(x)])} |' for k, x in ours.items()]
        L += [f'| {k}, 60 dB down, s | {row([(v, 2) for v in fades(x)])} |' for k, x in ours.items()]
        heard = {k: x / 10**(level(x, .3) / 20) for k, x in ours.items()}
        top = .9 / max(np.abs(x).max() for x in heard.values())
        for k, x in heard.items():
            if k != 'ANOTHER-TAKE':
                write_wav(out / f'{name}-{s.name}-{k}.wav', clip(x.copy(), top))
        (out / f'{name}-{s.name}.png').write_bytes(picture([ours[k] for k in ('REAL', 'NOW', 'OURS')]))
        L += ['', f'![real, now, fitted]({name}-{s.name}.png)', '', f'30 Hz to 16 kHz, {s.heard} s: the recording, ours now, ours fitted.']
    if fit.lone == CYMBAL and fit.judge != 'notes':   # (a tap is not heard) a better score than before is not a good sound
        # (by strokes that differ a little from the fitted ones, where it was judged on several: one alone may be luck)
        hits = OTHERS if len(fit.hits) > 1 else ((1., 1.),)
        wrong = [f'{s.name}: {", ".join(f)}' for s in fit.strokes if (f := faults(judge.over(s, values, hits if s.gesture == 'strike' else ((1., 1.),))))]
        L[2:2] = [f'**Not ready to be heard. {"; ".join(wrong)}.**' if wrong else 'Its shimmer, tone and wash are near enough the recordings\' to be heard.', '']
    credit = dict.fromkeys(r['source'] for r in used.values())
    L += ['', '## Recordings', ''] + [f"- {', '.join(k for k, r in used.items() if r['source'] == c)}: {SOURCES[c]['title']}, {SOURCES[c]['by']} ({SOURCES[c]['licence']}, https://github.com/{SOURCES[c]['repo']})" for c in credit]
    text = '\n'.join(L) + '\n'
    (out / 'report.md').write_text(text, encoding='utf-8', newline='\n')
    return text
