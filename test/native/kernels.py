"""The native kernels (dist/native, built by build/native.js) replaying the WebAssembly traces (test/native/trace.js).

    replay(lib, id, t, data)          -> (out, seconds): the native samples for all the trace's calls
    checkpoints(lib, id, t, data, n)  -> [(want, got)]: from each checkpoint, n calls, WebAssembly's and native
    waveform_db, band_error           -> how far apart

Run as a script to print, for each grid instrument, how far native is from WebAssembly and how fast it runs.
"""
import ctypes, json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
NATIVE = ROOT / 'dist' / 'native'
TRACES = NATIVE / 'traces'
LIB = NATIVE / {'win32': 'kit.dll', 'darwin': 'libkit.dylib'}.get(sys.platform, 'libkit.so')


def load():
    lib = ctypes.CDLL(str(LIB))
    lib.kit_ftz.restype = None
    lib.kit_ftz()   # this thread: subnormals to zero, as a native driver does in each of its threads
    return lib


def traces():
    index = json.loads((TRACES / 'traces.json').read_text())
    return {k: (v, (TRACES / f'{k}.bin').read_bytes() + (TRACES / f'{k}.snap.bin').read_bytes()) for k, v in index.items()}


def _voice(lib, id, t, state):
    """a native voice of instrument id, its state copied from bytes: (S, run, tape address, the buffer to keep)"""
    run, addr = getattr(lib, f'{id}_run'), getattr(lib, f'{id}_addr')
    run.argtypes, run.restype = [ctypes.c_void_p], ctypes.c_uint
    addr.argtypes, addr.restype = [ctypes.c_void_p, ctypes.c_int], ctypes.c_void_p
    size = t['size']
    buf = (ctypes.c_ubyte * (size + 64))()
    S = (ctypes.addressof(buf) + 63) & ~63                      # the state is 64-byte aligned (src/engine/c.js)
    ctypes.memmove(S, state, size)
    return S, run, addr(S, 4), buf


def _call(t, data, c):
    """call c's parameter block and the samples WebAssembly gave"""
    o = t['size'] + c * (t['paramBytes'] + 4 * t['chunk'])
    return data[o:o + t['paramBytes']], np.frombuffer(data, np.float32, t['chunk'], o + t['paramBytes'])


def _run(S, run, tape, t, data, calls):
    out = np.empty(len(calls) * t['chunk'], np.float32)
    blocks = [_call(t, data, c)[0] for c in calls]
    t0 = time.perf_counter()
    for i, block in enumerate(blocks):
        ctypes.memmove(S, block, len(block))
        n = run(S)
        out[i * t['chunk']:(i + 1) * t['chunk']] = np.ctypeslib.as_array((ctypes.c_float * n).from_address(tape))
    return out, time.perf_counter() - t0


def replay(lib, id, t, data):
    S, run, tape, _keep = _voice(lib, id, t, data[:t['size']])
    return _run(S, run, tape, t, data, range(t['calls']))


def checkpoints(lib, id, t, data, n):
    size, every, calls = t['size'], t['snap'], t['calls']
    base = size + calls * (t['paramBytes'] + 4 * t['chunk'])
    out = []
    for i, c0 in enumerate(range(0, calls, every)):
        S, run, tape, _keep = _voice(lib, id, t, data[base + i * size: base + (i + 1) * size])
        cs = range(c0, min(c0 + n, calls))
        out.append((np.concatenate([_call(t, data, c)[1] for c in cs]), _run(S, run, tape, t, data, cs)[0]))
    return out


def snapshot(t, data, i):
    """checkpoint i's state, and the call it was taken before"""
    size, base = t['size'], t['size'] + t['calls'] * (t['paramBytes'] + 4 * t['chunk'])
    return data[base + i * size: base + (i + 1) * size], i * t['snap']


def parts(lib, id, t, data, state, calls, nt):
    """the calls from a state, each batch as nt parts (runPart, docs/native.md step 12), part 0 on this thread and
    each other on a thread of its own, a Python barrier between their phases: (samples, the state after)"""
    import threading
    S, _run, tape, keep = _voice(lib, id, t, state)
    SYNC = ctypes.CFUNCTYPE(None, ctypes.c_void_p)
    part = getattr(lib, f'{id}_runPart')
    part.argtypes, part.restype = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, SYNC, ctypes.c_void_p], ctypes.c_uint
    out = []
    for c in calls:
        block = _call(t, data, c)[0]
        ctypes.memmove(S, block, len(block))
        barrier = threading.Barrier(nt)
        sync = SYNC(lambda _ctx: barrier.wait() and None)

        def other(i):
            lib.kit_ftz()   # as this thread (load)
            part(S, i, nt, sync, None)
        threads = [threading.Thread(target=other, args=(i,)) for i in range(1, nt)]
        for th in threads:
            th.start()
        n = part(S, 0, nt, sync, None)
        for th in threads:
            th.join()
        out.append(np.ctypeslib.as_array((ctypes.c_float * n).from_address(tape)).copy())
    return np.concatenate(out), bytes((ctypes.c_ubyte * t['size']).from_address(S))


def expected(t, data):
    return np.concatenate([_call(t, data, c)[1] for c in range(t['calls'])])


def db(x):
    return 10 * np.log10(x + 1e-30)


# the step 0 metric (test/reference/renders.js, bandsDb and bandError): 24 log bands from 40 Hz to 16 kHz over
# 8192-sample Hann frames, hop 4800
FRAME, HOP, NB = 8192, 4800, 24


def bands_db(x, rate=48000):
    edges = [round(40 * 400 ** (b / NB) * FRAME / rate) for b in range(NB + 1)]
    win = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(FRAME) / FRAME)
    out = []
    for s in range(0, len(x) - FRAME + 1, HOP):
        p = np.abs(np.fft.rfft(x[s:s + FRAME].astype(np.float64) * win)) ** 2
        out.append([db(p[edges[b]:max(edges[b + 1], edges[b] + 1)].sum()) for b in range(NB)])
    return np.array(out)


def band_error(ref, x):
    """{spectrum, envelope}: mean |dB difference| of the band spectrum over the whole, and of each frame's energy,
    over the values within 50 dB of the reference's top."""
    A, B = 10 ** (bands_db(ref) / 10), 10 ** (bands_db(x) / 10)
    def mean(a, b):
        keep = a > a.max() - 50
        return float(np.mean(np.abs(b[keep] - a[keep])))
    return {'spectrum': mean(db(A.sum(0)), db(B.sum(0))), 'envelope': mean(db(A.sum(1)), db(B.sum(1)))}


def waveform_db(ref, x):
    """the error's energy, dB below the reference's"""
    return float(db(np.sum((x.astype(np.float64) - ref) ** 2) / np.sum(ref.astype(np.float64) ** 2)))


if __name__ == '__main__':
    lib = load()
    for id, (t, data) in traces().items():
        want = expected(t, data)
        best = min(replay(lib, id, t, data)[1] for _ in range(5))
        got, _ = replay(lib, id, t, data)
        b = band_error(want, got)
        cp = max(waveform_db(w, g) for w, g in checkpoints(lib, id, t, data, 2))
        print(f"{id:7s} checkpoints (worst) {cp:6.1f} dB   the second: waveform {waveform_db(want, got):6.1f} dB, spectrum "
              f"{b['spectrum']:4.2f} dB, envelope {b['envelope']:4.2f} dB   1 s of sound in {best * 1000:4.0f} ms natively")
