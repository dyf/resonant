"""Reading FLAC and WAV files with NumPy alone, so that fitting needs nothing the project hasn't (RFC 9639)."""
import struct

import numpy as np


def _rice(data: bytes, pos: int, n: int, k: int, out: list) -> int:
    """n Rice-coded numbers of parameter k from bit `pos`; where they end"""
    mask = (1 << k) - 1
    for _ in range(n):
        q = 0
        while True:   # the zeros before a one
            b = pos >> 3
            w = (int.from_bytes(data[b:b + 8].ljust(8, b'\0'), 'big') << (pos & 7)) & 0xffffffffffffffff
            if w:
                z = 64 - w.bit_length()
                q += z
                pos += z + 1
                break
            q += 64 - (pos & 7)
            pos += 64 - (pos & 7)
            if b > len(data):
                raise ValueError('a FLAC file cut short')
        if k:
            b = pos >> 3
            v = q << k | (int.from_bytes(data[b:b + 8].ljust(8, b'\0'), 'big') >> (64 - (pos & 7) - k)) & mask
            pos += k
        else:
            v = q
        out.append(v >> 1 ^ -(v & 1))
    return pos


class _Bits:
    def __init__(self, data, pos):
        self.data, self.pos = data, pos

    def u(self, n):
        if not n:
            return 0
        a, b = self.pos >> 3, (self.pos + n + 7) >> 3
        if b > len(self.data):
            raise ValueError('a FLAC file cut short')
        v = int.from_bytes(self.data[a:b], 'big') >> (8 * b - self.pos - n) & ((1 << n) - 1)
        self.pos += n
        return v

    def s(self, n):
        v = self.u(n)
        return v - (1 << n) if n and v >> (n - 1) else v

    def unary(self):
        q = 0
        while not self.u(1):
            q += 1
        return q


FIXED = ((), (1,), (2, -1), (3, -3, 1), (4, -6, 4, -1))


def _residual(r, n, order):
    wide = r.u(2)
    if wide > 1:
        raise ValueError('a kind of FLAC residual this doesn\'t read')
    parts = 1 << r.u(4)
    out = []
    for p in range(parts):
        m = n // parts - (order if p == 0 else 0)
        k = r.u(5 if wide else 4)
        if k == (31 if wide else 15):
            bits = r.u(5)
            out += [r.s(bits) for _ in range(m)]
        else:
            r.pos = _rice(r.data, r.pos, m, k, out)
    return out


def _subframe(r, n, bits):
    if r.u(1):
        raise ValueError('a broken FLAC subframe')
    kind = r.u(6)
    waste = r.unary() + 1 if r.u(1) else 0
    bits -= waste
    if kind == 0:
        x = [r.s(bits)] * n
    elif kind == 1:
        x = [r.s(bits) for _ in range(n)]
    elif 8 <= kind <= 12 or kind >= 32:
        order = kind - 8 if kind < 32 else kind - 31
        x = [r.s(bits) for _ in range(order)]
        if kind < 32:
            c, shift = FIXED[order], 0
        else:
            precision, shift = r.u(4) + 1, 0
            shift = r.s(5)
            c = [r.s(precision) for _ in range(order)]
        c = c[::-1]
        for e in _residual(r, n, order):
            x.append(e + (sum(map(int.__mul__, c, x[-order:])) >> shift) if order else e)
    else:
        raise ValueError('a broken FLAC subframe')
    return np.array(x, np.int64) << waste


def flac(data: bytes) -> tuple[np.ndarray, int]:
    """(samples, channels) between -1 and 1, and the rate"""
    if data[:4] != b'fLaC':
        raise ValueError('not a FLAC file')
    at, last = 4, False
    rate = bits = 0
    while not last:
        last, kind, size = bool(data[at] & 128), data[at] & 127, int.from_bytes(data[at + 1:at + 4], 'big')
        if kind == 0:
            v = int.from_bytes(data[at + 14:at + 22], 'big')
            rate, bits, total = v >> 44, (v >> 36 & 31) + 1, v & (1 << 36) - 1
        at += 4 + size
    out, got = [], 0
    r = _Bits(data, 8 * at)
    while r.pos >> 3 < len(data) - 2 and (not total or got < total):
        if r.u(15) != 0b111111111111100:
            raise ValueError('a broken FLAC frame')
        r.u(1)
        size, _, chans, depth = r.u(4), r.u(4), r.u(4), r.u(3)
        r.u(1)
        lead = r.u(8)   # the frame's number, coded as UTF-8
        while lead & 0x40 and lead & 0x80:
            r.u(8)
            lead = lead << 1 & 0xff
        n = 192 if size == 1 else 576 << size - 2 if 2 <= size <= 5 else r.u(8) + 1 if size == 6 else r.u(16) + 1 if size == 7 else 256 << size - 8
        r.u({12: 8, 13: 16, 14: 16}.get(_, 0))
        r.u(8)
        b = {0: bits, 1: 8, 2: 12, 4: 16, 5: 20, 6: 24, 7: 32}[depth]
        if chans < 8:
            x = [_subframe(r, n, b) for _ in range(chans + 1)]
        else:
            p, q = _subframe(r, n, b + (chans == 9)), _subframe(r, n, b + (chans != 9))
            if chans == 8:
                x = [p, p - q]
            elif chans == 9:
                x = [p + q, q]
            else:
                m = p << 1 | q & 1
                x = [m + q >> 1, m - q >> 1]
        out.append(np.stack(x, 1))
        got += n
        r.pos = (r.pos + 7 & ~7) + 16
    return np.concatenate(out) / 2.0**(bits - 1), rate


def wav(data: bytes) -> tuple[np.ndarray, int]:
    if data[:4] != b'RIFF' or data[8:12] != b'WAVE':
        raise ValueError('not a WAV file')
    at, kind = 12, None
    while at + 8 <= len(data):
        name, size = data[at:at + 4], struct.unpack('<I', data[at + 4:at + 8])[0]
        body = data[at + 8:at + 8 + size]
        if name == b'fmt ':
            kind, chans, rate, _, _, bits = struct.unpack('<HHIIHH', body[:16])
            if kind == 0xfffe:
                kind = struct.unpack('<H', body[24:26])[0]
        elif name == b'data':
            if kind == 3:
                x = np.frombuffer(body, '<f4' if bits == 32 else '<f8').astype(float)
            elif kind == 1 and bits in (16, 24, 32):
                w = bits // 8
                b = np.frombuffer(body[:len(body) // w * w], np.uint8).reshape(-1, w)
                z = np.zeros((len(b), 4), np.uint8)
                z[:, 4 - w:] = b
                x = z.view('<i4')[:, 0] / 2.0**31
            else:
                raise ValueError(f'a kind of WAV this doesn\'t read ({kind}, {bits} bits)')
            return x[:len(x) // chans * chans].reshape(-1, chans), rate
        at += 8 + size + (size & 1)
    raise ValueError('a WAV file with no sound in it')


def write_wav(path, x: np.ndarray, rate: int = 48000) -> None:
    """one channel, 16 bits"""
    b = (np.clip(np.asarray(x), -1, 1) * 32767).round().astype('<i2').tobytes()
    with open(path, 'wb') as f:
        f.write(b'RIFF' + struct.pack('<I', 36 + len(b)) + b'WAVEfmt ' + struct.pack('<IHHIIHH', 16, 1, 1, rate, 2 * rate, 2, 16) + b'data' + struct.pack('<I', len(b)) + b)
