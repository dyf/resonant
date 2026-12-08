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


def set_wash(page, v):
    page.evaluate('v => { const w = document.getElementById("wash"); w.value = v; w.dispatchEvent(new Event("input")); }', v)


def play_cymbal(page, backend, crash):
    """Hits ring on modes; the grid takes over (a crash, or the finger) and hands back afterwards."""
    cx, cy = centre(page)
    page.mouse.click(cx + 60, cy - 30)                      # first hit starts audio
    page.click(f'#engine button[data-v={backend}]')
    page.click('#inst button[data-v=crash]')
    set_wash(page, 0)                                      # (software WebGPU can't keep up with the crash kernel)
    wait_status(page, f'Crash on the {backend.upper()}', timeout=120000)
    set_grid(page, 28)
    wait_status(page, 'modes for clean ringing', timeout=60000)
    cx, cy = centre(page)                                  # the panel clicks scrolled the page
    page.mouse.click(cx + 40, cy - 40)
    page.wait_for_function('document.getElementById("mTitle").textContent.includes("modes")', timeout=120000)
    if crash:
        set_wash(page, 1)
        page.mouse.click(cx - 40, cy + 30)
    else:                                                    # finger press
        page.mouse.move(cx - 40, cy + 30); page.keyboard.down('Shift'); page.mouse.down()
    page.wait_for_function('document.getElementById("mTitle").textContent.includes("grid")', timeout=20000)
    if not crash:
        page.mouse.up(); page.keyboard.up('Shift')
    page.wait_for_function('document.getElementById("mTitle").textContent.includes("modes")', timeout=120000)
    assert not page.errors, page.errors


def test_cpu_backend_switches_engines(page, server):
    page.goto(f'{server}/dist/resonant.html#engine=gpu')
    wait_status(page, 'Drum on the GPU')
    play_cymbal(page, 'cpu', crash=True)


def test_gpu_backend_switches_engines(page, server):
    page.goto(f'{server}/dist/resonant.html#engine=gpu')
    wait_status(page, 'Drum on the GPU')
    # software WebGPU is far too slow for the crash kernel in real time, so the GPU round trip uses the finger
    play_cymbal(page, 'gpu', crash=False)
