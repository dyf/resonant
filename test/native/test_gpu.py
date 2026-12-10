"""The C++ runtime's GPU natively (docs/native.md, module 10): Dawn (build/dawn.js) linked by the native build finds
an adapter that can run the kernels. Skipped when the build has no GPU (no Dawn for this machine, or
RESONANT_NO_GPU) or the machine has no adapter.
"""
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PROBE = ROOT / 'build-native' / ('gpu_probe.exe' if sys.platform == 'win32' else 'gpu_probe')


def test_probe_finds_an_adapter():
    if not PROBE.exists():
        pytest.skip('no build-native/gpu_probe: npm run runtime with Dawn')
    r = subprocess.run([str(PROBE)], capture_output=True, text=True, timeout=60)
    if r.returncode == 1 and r.stdout.startswith('no adapter'):
        pytest.skip(r.stdout.strip())
    assert r.returncode == 0, r.stdout + r.stderr
    info = dict(line.split(': ', 1) for line in r.stdout.strip().splitlines())
    assert info['adapter']
    # what the kernels need: 256 threads a workgroup at least, and 16 KiB of workgroup memory (a 64-cell grid's two)
    threads, bytes_ = info['workgroup'].replace(' invocations', '').replace(' bytes', '').split(', ')
    assert int(threads) >= 256 and int(bytes_) >= 16384, r.stdout
