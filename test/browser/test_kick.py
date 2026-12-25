"""The kick drum on the page: plays, its controls rebuild the model, the buried stroke and the mics work."""
from test_ui import centre, wait_status


def set_slider(page, id, v):
    page.evaluate('([id, v]) => { const w = document.getElementById(id); w.value = v; w.dispatchEvent(new Event("input")); }', [id, v])


def test_kick_plays(page, server):
    page.goto(f'{server}/dist/resonant.html#view=piece&engine=gpu')
    wait_status(page, 'Drum on the GPU')
    page.click('#engine button[data-v=cpu]')
    wait_status(page, 'Drum on the CPU')
    cx, cy = centre(page)
    page.mouse.click(cx + 60, cy - 30)                         # first hit starts audio
    page.click('#inst button[data-v=kick]')
    wait_status(page, 'Kick on the CPU')
    assert page.is_visible('#resoGrp') and page.is_visible('#kmicGrp') and page.is_hidden('#shapeGrp')
    assert page.inner_text('#hz').endswith('Hz')
    page.mouse.click(cx, cy)
    page.wait_for_function('document.getElementById("gpuPct").textContent.includes("%")', timeout=20000)
    for id, v in [('tension', 0.8), ('reso', -0.5), ('damp', 0.9), ('hard', 1)]:
        set_slider(page, id, v)
    page.click('#port button[data-v="6.7"]')
    page.click('#kmic button[data-v=front]')
    page.wait_for_timeout(300)
    page.mouse.click(cx, cy)
    page.mouse.move(cx, cy); page.keyboard.down('Shift'); page.mouse.down(); page.wait_for_timeout(300); page.mouse.up(); page.keyboard.up('Shift')
    page.click('#rate button[data-v="40000"]')
    wait_status(page, '40,000 steps a second')
    page.mouse.click(cx, cy)
    page.wait_for_timeout(500)
    load = page.inner_text('#gpuPct')
    page.click('#inst button[data-v=drum]')
    wait_status(page, 'Drum on the')
    assert not page.errors, page.errors
    print('kick load', load)


def test_kick_and_toms_on_the_gpu(page, server):
    """With the GPU engine the kick and toms run on its modal kernel (checked against the CPU in test/runtime/gpu*.test.js);
    here: they build, a stroke is heard, retuning carries on. Software WebGPU runs it far slower than real time."""
    from test_ui import wait_status, centre
    page.goto(f'{server}/dist/resonant.html#view=piece&engine=gpu')
    wait_status(page, 'Drum on the GPU')
    cx, cy = centre(page)
    page.mouse.click(cx + 60, cy - 30)                     # starts audio
    page.click('#inst button[data-v=tom1]')
    wait_status(page, 'Tom 1 on the GPU', timeout=120000)

    def heard(inst, key):
        page.evaluate('kitPeaks()')
        page.keyboard.press(key)
        for _ in range(60):
            page.wait_for_timeout(500)
            p = page.evaluate('kitPeaks()')[inst]
            assert p['where'] == 'gpu'
            if p['peak'] > 1e-3:
                return
        raise AssertionError(f'{inst}: nothing heard; meter {page.inner_text("#mTitle")} {page.inner_text("#gpuPct")}; {page.inner_text("#stat")}')
    page.wait_for_timeout(1500)
    heard('tom1', 'u')
    hz = page.inner_text('#hz')
    page.evaluate('() => { const w = document.getElementById("tension"); w.value = 0.8; w.dispatchEvent(new Event("input")); }')
    # the new tuning waits for the GPU to finish its batches (seconds, in software), then takes over the motion
    page.wait_for_function('hz => document.getElementById("hz").textContent !== hz', arg=hz, timeout=90000)
    page.click('#inst button[data-v=kick]')   # software WebGPU can't run tom and kick in step: only see that it builds
    wait_status(page, 'Kick on the GPU', timeout=120000)
    assert not page.inner_text('#err') and not page.errors, (page.inner_text('#err'), page.errors)
