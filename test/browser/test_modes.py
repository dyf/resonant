"""Hybrid playing: the cymbal rings on modes and hands crashes and the finger to the grid, on both backends, in the
page. (The GPU against the CPU across a handover: test/runtime/gpu-offline.test.js.)"""
from test_ui import centre, set_grid, wait_status


def set_wash(page, v):
    page.evaluate('v => { const w = document.getElementById("wash"); w.value = v; w.dispatchEvent(new Event("input")); }', v)


def record_engine(page, piece):
    """Log what plays the piece ('modal', 'grid' or 'asleep') at each change, from the voice's own reports, in
    engineLog. A crash is on the grid for only 0.2 s: a page that paints slowly (software rendering on a 2-core CI
    runner) never shows it in the meter's title, but a report says grid if the grid ran at all since the last."""
    page.evaluate("""p => {
      const v = kitVoices.get(p), refresh = v.refresh;
      window.engineLog = [];
      v.refresh = function (...a) {
        const r = refresh.apply(this, a), e = this.asleep ? 'asleep' : this.engine;
        if (engineLog.at(-1) !== e) engineLog.push(e);
        return r;
      };
    }""", piece)


def wait_engine(page, want, timeout=120000):
    """Until engineLog holds the engines in want, in that order (others may come between)."""
    try:
        page.wait_for_function('w => { let i = 0; for (const e of engineLog) if (e === w[i]) i++; return i >= w.length; }',
                               arg=want, timeout=timeout, polling=50)
    except Exception as e:
        raise AssertionError(f"never {want}: {page.evaluate('engineLog')}; {page.inner_text('#stat')!r}") from e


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
    record_engine(page, 'crash')
    cx, cy = centre(page)                                  # the panel clicks scrolled the page
    page.mouse.click(cx + 40, cy - 40)
    wait_engine(page, ['modal'])
    page.evaluate('engineLog.length = 0')
    if crash:
        set_wash(page, 1)
        page.mouse.click(cx - 40, cy + 30)
    else:                                                    # finger press
        page.mouse.move(cx - 40, cy + 30); page.keyboard.down('Shift'); page.mouse.down()
    wait_engine(page, ['grid'])
    if not crash:
        page.mouse.up(); page.keyboard.up('Shift')
    wait_engine(page, ['grid', 'modal'])
    assert not page.errors, page.errors


def test_cpu_backend_switches_engines(page, server):
    page.goto(f'{server}/dist/resonant.html#view=piece&engine=gpu')
    wait_status(page, 'Drum on the GPU')
    play_cymbal(page, 'cpu', crash=True)


def test_gpu_backend_switches_engines(page, server):
    page.goto(f'{server}/dist/resonant.html#view=piece&engine=gpu')
    wait_status(page, 'Drum on the GPU')
    # software WebGPU is far too slow for the crash kernel in real time, so the GPU round trip uses the finger
    play_cymbal(page, 'gpu', crash=False)
