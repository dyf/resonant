"""phrase.py <json> <tag>: a short phrase on the whole piano, dry and with the pedal down; and a chord let go against one held by the pedal"""
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np

import grand as grand2

H = Path(__file__).parent
v = json.loads((H / sys.argv[1]).read_text())
soft, hard = v['vel4'], v['vel16']
mid = (soft * hard)**.5
NOTES = [(0, 16, .5), (.0, 40, .22), (.25, 44, .22), (.5, 47, .22), (.75, 52, .22), (1.0, 56, .22), (1.25, 59, .22), (1.5, 64, .5), (2.0, 28, .4), (2.0, 47, .4), (2.0, 52, .4), (2.0, 56, .4)]


def wav(p, x):
    b = (np.clip(x, -1, 1) * 32767).round().astype('<i2').tobytes()
    p.write_bytes(b'RIFF' + struct.pack('<I', 36 + len(b)) + b'WAVEfmt ' + struct.pack('<IHHIIHH', 16, 1, 2, 48000, 192000, 4, 16) + b'data' + struct.pack('<I', len(b)) + b)


out = []
for pedal in ((), ((0, 1), (4.4, 1), (4.6, 0))):
    t = time.time()
    x, M, Q = grand2.play(v, [(a + .05, k, mid * (1.15 if a == 2 else 1), z) for a, k, z in NOTES], 5.5, pedal, over=1, land=v['land'])
    print(f'{5.5 / (time.time() - t):.1f} times real time on one core, {len(set(k for _, k, _ in NOTES))} keys played, {M} string modes, {Q} of the board, peak {np.abs(x).max():.3f}')
    x[-9600:] *= np.linspace(1, 0, 9600)[:, None]
    out.append(x)
g = .8 / max(np.abs(x).max() for x in out)
for x, n in zip(out, ('no-pedal', 'with-pedal')):
    wav(H / 'clips' / f'{sys.argv[2]}-phrase-{n}-OURS.wav', x * g)
