"""The hi-hat on the page: plays on both engines, the pedal and the foot work."""
from test_ui import centre, wait_status
from test_kick import set_slider


def test_hihat_plays(page, server):
    page.goto(f'{server}/dist/resonant.html#view=piece&engine=gpu')
    wait_status(page, 'Drum on the GPU')
    cx, cy = centre(page)
    page.mouse.click(cx + 60, cy - 30)
    page.click('#engine button[data-v=cpu]')
    wait_status(page, 'Drum on the CPU')
    page.click('#inst button[data-v=hihat]')
    wait_status(page, 'Hi-hat on the CPU')
    assert page.is_visible('#pedalGrp') and page.is_visible('#footGrp') and page.is_visible('#washGrp') and page.is_hidden('#portGrp')
    box = page.locator('#fig').bounding_box()
    left = (box['x'] + box['width'] * 0.3, cy)                       # the top cymbal is drawn on the left
    page.mouse.click(*left)
    page.wait_for_function('document.getElementById("gpuPct").textContent.includes("%")', timeout=20000)
    set_slider(page, 'pedal', 1)
    page.wait_for_timeout(200)
    page.mouse.click(*left)
    set_slider(page, 'pedal', 0)
    page.locator('#foot').dispatch_event('pointerdown'); page.wait_for_timeout(150); page.locator('#foot').dispatch_event('pointerup')
    page.keyboard.down('KeyF'); page.wait_for_timeout(100); page.keyboard.up('KeyF')
    set_slider(page, 'wash', 0)                                       # software WebGPU: keep the GPU leg light
    page.click('#engine button[data-v=gpu]')
    wait_status(page, 'Hi-hat on the GPU', timeout=120000)
    page.mouse.click(*left)
    page.locator('#foot').dispatch_event('pointerdown'); page.wait_for_timeout(150); page.locator('#foot').dispatch_event('pointerup')
    page.wait_for_timeout(300)
    assert not page.errors, page.errors
