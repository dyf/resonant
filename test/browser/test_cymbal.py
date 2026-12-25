"""The cymbal in the page, on both backends: a stroke, a crash and a finger play on the grid; on the CPU it falls asleep."""
from test_ui import centre, set_grid, wait_status


def set_control(page, name, v):
    page.evaluate('([n, v]) => { const w = document.getElementById(n); w.value = v; w.dispatchEvent(new Event("input")); }', [name, v])


def record_engine(page, piece):
    """Log what plays the piece ('grid' or 'asleep') at each change, from the voice's own reports, in engineLog: a page
    that paints slowly (software rendering on a 2-core CI runner) may never show it in the meter's title."""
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
    """A stroke plays on the grid, then a crash or the finger; with a crash, damped, it falls asleep, and a stroke wakes it."""
    cx, cy = centre(page)
    page.mouse.click(cx + 60, cy - 30)                      # first hit starts audio
    page.click(f'#engine button[data-v={backend}]')
    page.click('#inst button[data-v=crash]')
    set_control(page, 'wash', 0)                            # (software WebGPU can't keep up with the crash kernel)
    wait_status(page, f'Crash on the {backend.upper()}', timeout=120000)
    set_grid(page, 28)                                      # (under its least: it takes 36)
    wait_status(page, '36×36', timeout=60000)
    record_engine(page, 'crash')
    cx, cy = centre(page)                                  # the panel clicks scrolled the page
    page.mouse.click(cx + 40, cy - 40)
    wait_engine(page, ['grid'])
    if crash:
        set_control(page, 'wash', 1)
        page.mouse.click(cx - 40, cy + 30)
    else:                                                    # finger press
        page.mouse.move(cx - 40, cy + 30); page.keyboard.down('Shift'); page.mouse.down()
        page.wait_for_timeout(300)
        page.mouse.up(); page.keyboard.up('Shift')
        page.wait_for_timeout(500)
        assert page.evaluate('engineLog') == ['grid']
        assert not page.errors, page.errors
        return                                               # (software WebGPU takes minutes to play it to its sleep)
    set_control(page, 'damp', 1)
    wait_engine(page, ['grid', 'asleep'])
    page.evaluate('engineLog.length = 0')
    page.mouse.click(cx + 40, cy - 40)
    wait_engine(page, ['grid'])
    assert not page.errors, page.errors


def test_cymbal_on_the_cpu(page, server):
    page.goto(f'{server}/dist/resonant.html#view=piece&engine=gpu')
    wait_status(page, 'Drum on the GPU')
    play_cymbal(page, 'cpu', crash=True)


def test_cymbal_on_the_gpu(page, server):
    page.goto(f'{server}/dist/resonant.html#view=piece&engine=gpu')
    wait_status(page, 'Drum on the GPU')
    # software WebGPU is far too slow for the crash kernel in real time, so the GPU gets the finger
    play_cymbal(page, 'gpu', crash=False)
