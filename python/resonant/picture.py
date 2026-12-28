"""A render as a picture and as levels (Render.spectrogram, Render.levels): NumPy alone, the PNG and its lettering
included, so the package needs nothing else."""
import struct
import zlib

import numpy as np

FLOOR = -120.0        # dB: silence
SILENT = -70.0        # dB below which a hit made no sound (an unstruck snare hums at about -80)
RANGE = 70.0          # dB from a strip's loudest (darkest) to nothing
LOW, HIGH = 30.0, 16000.0   # Hz: a strip's bottom and top

# louder, darker: white to the darkest of one blue
RAMP = ['ffffff', 'cce3fd', '9dc8f7', '6aabf1', '338ced', '2370cd', '1757ac', '0e3d7e', '071f40']
INK, SOFT, GRID = (0x19, 0x19, 0x19), (0x66, 0x66, 0x66), (0xd8, 0xd8, 0xd8)

# 5 by 7 letters, a row a number (its 5 bits, the left one first)
_FONT = {
    'a': (0, 0, 14, 1, 15, 17, 15), 'b': (16, 16, 30, 17, 17, 17, 30), 'c': (0, 0, 14, 16, 16, 17, 14),
    'd': (1, 1, 15, 17, 17, 17, 15), 'e': (0, 0, 14, 17, 31, 16, 14), 'f': (6, 8, 28, 8, 8, 8, 8),
    'g': (0, 15, 17, 17, 15, 1, 14), 'h': (16, 16, 30, 17, 17, 17, 17), 'i': (4, 0, 12, 4, 4, 4, 14),
    'j': (2, 0, 6, 2, 2, 18, 12), 'k': (16, 16, 18, 20, 24, 20, 18), 'l': (12, 4, 4, 4, 4, 4, 14),
    'm': (0, 0, 26, 21, 21, 21, 21), 'n': (0, 0, 30, 17, 17, 17, 17), 'o': (0, 0, 14, 17, 17, 17, 14),
    'p': (0, 0, 30, 17, 30, 16, 16), 'q': (0, 0, 15, 17, 15, 1, 1), 'r': (0, 0, 22, 25, 16, 16, 16),
    's': (0, 0, 15, 16, 14, 1, 30), 't': (8, 8, 28, 8, 8, 9, 6), 'u': (0, 0, 17, 17, 17, 19, 13),
    'v': (0, 0, 17, 17, 17, 10, 4), 'w': (0, 0, 17, 17, 21, 21, 10), 'x': (0, 0, 17, 10, 4, 10, 17),
    'y': (0, 0, 17, 17, 15, 1, 14), 'z': (0, 0, 31, 2, 4, 8, 31),
    '0': (14, 17, 19, 21, 25, 17, 14), '1': (4, 12, 4, 4, 4, 4, 14), '2': (14, 17, 1, 2, 4, 8, 31),
    '3': (31, 2, 4, 2, 1, 17, 14), '4': (2, 6, 10, 18, 31, 2, 2), '5': (31, 16, 30, 1, 1, 17, 14),
    '6': (6, 8, 16, 30, 17, 17, 14), '7': (31, 1, 2, 4, 8, 8, 8), '8': (14, 17, 17, 14, 17, 17, 14),
    '9': (14, 17, 17, 15, 1, 2, 12), '.': (0, 0, 0, 0, 0, 12, 12), '-': (0, 0, 0, 31, 0, 0, 0), ' ': (0,) * 7,
}


def _db(x: float) -> float:
    return max(FLOOR, 20 * float(np.log10(max(x, 1e-12))))


def _plays(events: list[dict]) -> list[dict]:
    """The events that start a sound: strokes, the foot's chick, notes and chords (not their ends)."""
    return [e for e in events if e.get('gesture') == 'strike' or (e.get('gesture') in ('note', 'chord') and e.get('on'))]


def _fader(n: int, rate: float, events: list[dict], piece: str, gain: float, kit: dict) -> np.ndarray:
    """a piece's gain at each of n samples: its place in the kit's mix, and its level as it is set on the way"""
    out = np.full(n, gain * 10 ** (kit.get(piece, {}).get('level', 0) / 20))
    for e in sorted(events, key=lambda e: e.get('t', 0)):
        if e['piece'] == piece and 'level' in (e.get('set') or {}):
            out[int(e.get('t', 0) * rate):] = gain * 10 ** (e['set']['level'] / 20)
    return out


def levels(mix: np.ndarray, stems: dict, rate: float, events: list[dict], gains: dict, kit: dict | None = None) -> dict[str, dict]:
    def level(x: np.ndarray) -> dict:   # x: (channels, n)
        n = max(1, int(0.4 * rate))
        power = np.concatenate([[0.0], np.cumsum((x.astype(np.float64) ** 2).mean(0))])
        if len(power) > n:
            loud = (power[n:] - power[:-n]).max() / n
        else:
            loud = power[-1] / max(1, len(power) - 1)
        return {'loud': round(_db(max(loud, 0.0) ** 0.5), 1), 'peak': round(_db(float(np.abs(x).max(initial=0))), 1)}

    out = {'mix': level(mix)}
    for p, x in sorted(stems.items(), key=lambda s: list(gains).index(s[0])):   # in the kit's order
        silent = []
        for e in _plays(events):
            a = int(e.get('t', 0) * rate)
            if e['piece'] == p and a < len(x) and _db(float(np.abs(x[a:a + int(0.1 * rate)]).max(initial=0))) < SILENT:
                silent.append(e.get('t', 0))
        out[p] = {**level(x[None, :] * _fader(len(x), rate, events, p, gains.get(p, 1), kit or {})), 'silent': silent}
    return out


def _bands(x: np.ndarray, rate: float, width: int, height: int) -> np.ndarray:
    """(height, width) dB: x's spectrum at width times along it, its frequencies evenly spaced in pitch, the top first"""
    n = 1 << round(np.log2(0.06 * rate))   # about 60 ms: low notes told apart, a fast hi-hat's strokes too
    win = np.hanning(n)
    pad = np.concatenate([np.zeros(n // 2), x.astype(np.float64), np.zeros(n)])
    starts = ((np.arange(width) + 0.5) * len(x) / width).astype(int)
    freqs = np.geomspace(min(HIGH, rate / 2 * 0.95), LOW, height) * n / rate   # in bins
    edges = np.sqrt(freqs[:-1] * freqs[1:])
    hi, lo = np.concatenate([[freqs[0]], edges]), np.concatenate([edges, [freqs[-1]]])
    out = np.empty((height, width))
    for a in range(0, width, 256):
        power = np.abs(np.fft.rfft(pad[starts[a:a + 256, None] + np.arange(n)] * win)) ** 2 / (win.sum() / 2) ** 2
        for r in range(height):
            i, j = int(np.ceil(lo[r])), int(np.floor(hi[r]))
            if j > i:    # several bins to a row: the strongest
                out[r, a:a + 256] = power[:, i:j + 1].max(1)
            else:        # between two bins
                k = int(freqs[r])
                f = freqs[r] - k
                out[r, a:a + 256] = (1 - f) * power[:, k] + f * power[:, k + 1]
    return 10 * np.log10(np.maximum(out, 1e-12))


def _png(img: np.ndarray) -> bytes:
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data))
    h, w, _ = img.shape
    rows = np.zeros((h, 1 + 3 * w), np.uint8)   # each row: no filter, then its pixels
    rows[:, 1:] = img.reshape(h, -1)
    return (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0))
            + chunk(b'IDAT', zlib.compress(rows.tobytes(), 6)) + chunk(b'IEND', b''))


def _write(img: np.ndarray, text: str, x: int, y: int, ink=INK, scale: int = 2, right: bool = False) -> None:
    """text with its top left corner at (x, y), or its top right (right)"""
    if right:
        x -= (6 * len(text) - 1) * scale
    for c in text.lower():
        for r, bits in enumerate(_FONT.get(c, _FONT['-'])):
            for b in range(5):
                if bits >> (4 - b) & 1:
                    img[y + r * scale:y + (r + 1) * scale, x + b * scale:x + (b + 1) * scale] = ink
        x += 6 * scale


def _tick_step(seconds: float) -> float:
    for s in (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 30, 60, 120, 300, 600):
        if seconds / s <= 12:
            return s
    return 1200


def spectrogram(mix: np.ndarray, stems: dict, rate: float, events: list[dict], level: dict, width: int = 1200) -> bytes:
    LEFT, RIGHT, HITS, GAP, AXIS, TOP = 190, 24, 16, 14, 34, 10   # pixels: margins, the lane of hits, between strips
    if width < LEFT + RIGHT + 100:
        raise ValueError(f'a spectrogram is {LEFT + RIGHT + 100} pixels wide or more, not {width}')
    if mix.shape[1] == 0:
        raise ValueError('nothing rendered: no spectrogram')
    strips = [('mix', mix.mean(0), 150)] + [(p, stems[p], 100) for p in level if p != 'mix']
    W, seconds = width - LEFT - RIGHT, mix.shape[1] / rate
    H = TOP + sum(HITS + h + GAP for _, _, h in strips) + AXIS
    img = np.full((H, width, 3), 255, np.uint8)
    ramp = np.array([[int(c[i:i + 2], 16) for i in (0, 2, 4)] for c in RAMP], float)
    step = _tick_step(seconds)
    times = np.arange(0, int(seconds / step + 1e-9) + 1) * step
    top_hz = min(HIGH, rate / 2 * 0.95)
    y = TOP
    for name, x, h in strips:
        y0 = y + HITS
        S = _bands(x, rate, W, h)
        peak = S.max()
        v = np.clip((S - peak) / RANGE + 1, 0, 1) if peak > SILENT else np.zeros_like(S)   # a silent strip stays blank
        k = v * (len(RAMP) - 1)
        i = np.minimum(k.astype(int), len(RAMP) - 2)
        f = (k - i)[..., None]
        img[y0:y0 + h, LEFT:LEFT + W] = ((1 - f) * ramp[i] + f * ramp[i + 1]).round()
        img[y0 + h, LEFT:LEFT + W] = GRID
        for hz, text in ((100, '100 hz'), (1000, '1 khz'), (10000, '10 khz')):
            if hz < top_hz:
                r = y0 + int(round(np.log(top_hz / hz) / np.log(top_hz / LOW) * (h - 1)))
                img[r, LEFT - 6:LEFT] = SOFT
                _write(img, text, LEFT - 10, r - 3, SOFT, 1, right=True)
        if name != 'mix':   # its hits, over the strip
            for e in _plays(events):
                c = LEFT + int(e.get('t', 0) / seconds * W)
                if e['piece'] == name and c < LEFT + W:
                    tall = 3 + int(round((HITS - 5) * min(1.0, e.get('vel', 0.8 if 'on' in e else 1))))
                    img[y0 - 1 - tall:y0 - 1, c:c + 2] = INK
        _write(img, name, 10, y0 + 2)
        _write(img, f"{level[name]['loud']:.1f} db", 10, y0 + 24, SOFT, 1)
        if silent := len(level[name].get('silent', [])):
            _write(img, f'{silent} silent', 10, y0 + 38, SOFT, 1)
        y = y0 + h + GAP
    for t in times:
        c = LEFT + min(W - 1, int(t / seconds * W))
        img[y - GAP + 1:y - GAP + 7, c] = SOFT
        text = f'{t:g}'
        _write(img, text, c - 3 * len(text), y - GAP + 10, SOFT, 1)
    _write(img, 's', LEFT + W + 12, y - GAP + 10, SOFT, 1)
    return _png(img)
