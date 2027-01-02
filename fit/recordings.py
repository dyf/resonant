"""The recordings fits are made to: where each comes from (recordings.json), and fetching them.

They are other people's work and large, so they are not in this repository: `python -m fit fetch` gets the ones a fit
needs into `recordings/` (or $RESONANT_RECORDINGS), each checked against the checksum here.
"""
import hashlib
import json
import os
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

from .sounds import channels

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = json.loads((Path(__file__).parent / 'recordings.json').read_text(encoding='utf-8'))
SOURCES, RECORDINGS = MANIFEST['sources'], MANIFEST['recordings']


def folder() -> Path:
    return Path(os.environ.get('RESONANT_RECORDINGS') or ROOT / 'recordings')


def _entry(name: str) -> dict:
    if name not in RECORDINGS:
        raise ValueError(f'no recording {name!r} in fit/recordings.json')
    return RECORDINGS[name]


def path(name: str) -> Path:
    return folder() / (name + Path(_entry(name)['path']).suffix)


def blob(data: bytes) -> str:
    """git's own checksum of a file, as the repositories they come from list it"""
    return hashlib.sha1(b'blob %d\0' % len(data) + data).hexdigest()


def fetch(names) -> list[str]:
    """Download those not here yet; the names of those it did."""
    got = []
    for name in dict.fromkeys(names):
        e, p = _entry(name), path(name)
        if p.exists():
            continue
        s = SOURCES[e['source']]
        with urllib.request.urlopen(f"https://raw.githubusercontent.com/{s['repo']}/{s['commit']}/{urllib.parse.quote(e['path'])}", timeout=60) as r:
            data = r.read()
        if blob(data) != e['blob']:
            raise ValueError(f'{name}: what was downloaded is not the file expected')
        p.parent.mkdir(parents=True, exist_ok=True)
        part = p.with_suffix('.part')
        part.write_bytes(data)
        part.replace(p)
        got.append(name)
    return got


def load(name: str, both: bool = False) -> np.ndarray:
    """one channel at 48 kHz, or (both) each of them, a column each; decoded once, then kept beside the file"""
    p = path(name)
    if not p.exists():
        raise FileNotFoundError(f'{p} is not here: `python -m fit fetch` downloads what the fits need')
    kept = p.with_suffix('.both.npy' if both else '.npy')
    if kept.exists() and kept.stat().st_mtime >= p.stat().st_mtime:
        return np.load(kept).astype(float)
    x = channels(p)
    x = x if both else x.mean(1)
    if not np.abs(x).max(initial=0) > 0:
        raise ValueError(f'{name}: the recording is silent')
    part = kept.with_name(f'{kept.stem}.{os.getpid()}.npy')
    np.save(part, x.astype(np.float32))
    part.replace(kept)
    return x.astype(np.float32).astype(float)
