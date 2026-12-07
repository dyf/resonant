"""The kick drum on the page: plays, its controls rebuild the model, the buried stroke and the mics work."""
from test_ui import centre, wait_status


def set_slider(page, id, v):
    page.evaluate('([id, v]) => { const w = document.getElementById(id); w.value = v; w.dispatchEvent(new Event("input")); }', [id, v])


def test_kick_plays(page, server):
    page.goto(f'{server}/dist/drumkit.html')
    wait_status(page, 'Drum on the GPU')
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
    page.click('#port button[data-v="6"]')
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
