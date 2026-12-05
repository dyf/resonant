"""Hybrid playing: the cymbal rings on modes and hands crashes and the finger to the grid, on both backends."""
from test_ui import centre, set_grid, wait_status


def test_handover_into_gpu_grid_matches_cpu_grid(page, server):
    page.goto(f'{server}/dist/test/harness.html')
    page.wait_for_function('window.harnessReady === true')
    r = page.evaluate('sc => runHandover(sc)', dict(G=28, R=12, ui={'tension': 0.6, 'damp': 0.3, 'wash': 0.0}, pre=300, post=200))
    assert not page.errors, page.errors
    g, c = r['gpu'], r['cpu']
    peak = max(abs(v) for v in c)
    assert peak > 0
    err = max(abs(a - b) for a, b in zip(g, c))
    assert err <= 1e-3 * peak, f'GPU vs CPU after a handover: {err:.3g} vs peak {peak:.3g}'


def engine_title(page):
    return page.inner_text('#mTitle')


def play_cymbal(page, backend):
    cx, cy = centre(page)
    page.mouse.click(cx + 60, cy - 30)                      # first hit starts audio
    page.click(f'#engine button[data-v={backend}]')
    page.click('#inst button[data-v=cymbal]')
    wait_status(page, f'Cymbal on the {backend.upper()}', timeout=120000)
    set_grid(page, 28)
    wait_status(page, 'modes for clean ringing', timeout=60000)
    page.evaluate('() => { const w = document.getElementById("wash"); w.value = 0; w.dispatchEvent(new Event("input")); }')
    page.mouse.click(cx + 40, cy - 40)
    page.wait_for_function('document.getElementById("mTitle").textContent.includes("modes")', timeout=20000)
    page.evaluate('() => { const w = document.getElementById("wash"); w.value = 1; w.dispatchEvent(new Event("input")); }')
    page.mouse.click(cx - 40, cy + 30)
    page.wait_for_function('document.getElementById("mTitle").textContent.includes("grid")', timeout=20000)
    # a crash fades and hands back (software WebGPU is slow, so allow plenty of time)
    page.wait_for_function('document.getElementById("mTitle").textContent.includes("modes")', timeout=120000)
    assert not page.errors, page.errors


def test_cpu_backend_switches_engines(page, server):
    page.goto(f'{server}/dist/drumkit.html')
    wait_status(page, 'Drum on the GPU')
    play_cymbal(page, 'cpu')


def test_gpu_backend_switches_engines(page, server):
    page.goto(f'{server}/dist/drumkit.html')
    wait_status(page, 'Drum on the GPU')
    play_cymbal(page, 'gpu')
