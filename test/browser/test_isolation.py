"""The page and cross-origin isolation (docs/native.md, step 11): the mix's shared memory needs it. Served with the
headers (npm run serve, the tests' server) it is isolated; on a host without them, the service worker beside the page
(dist/coi-sw.js) adds them after one reload; where that cannot work, the page says why and plays nothing."""
from test_ui import centre, wait_status


def plays(page):
    cx, cy = centre(page)
    page.mouse.click(cx + 60, cy - 30)                     # first hit starts audio
    page.wait_for_function('() => cpuUsage().load > 0', timeout=30000)
    page.evaluate('kitPeaks()')
    page.keyboard.press('k')
    page.wait_for_timeout(1000)
    return page.evaluate('kitPeaks()')


def test_served_isolated(page, server):
    page.goto(f'{server}/dist/resonant.html#engine=cpu')
    wait_status(page, 'Drum on the CPU')
    assert page.evaluate('crossOriginIsolated')
    assert page.evaluate('navigator.serviceWorker.controller') is None   # no need of it
    assert plays(page)['snare']['peak'] > 1e-3
    assert not page.errors, page.errors


def test_static_host_isolated_by_the_service_worker(page, plain_server):
    page.goto(f'{plain_server}/dist/resonant.html#engine=cpu')
    # it registers coi-sw.js and reloads once, under it
    page.wait_for_function('crossOriginIsolated', timeout=60000)
    assert page.evaluate('!!navigator.serviceWorker.controller')
    wait_status(page, 'Drum on the CPU')
    assert plays(page)['snare']['peak'] > 1e-3
    assert not page.errors, page.errors


def test_not_isolated_says_so(browser, plain_server):
    """Without the headers and with service workers refused (as opened from disk), the page says why and plays
    nothing; it does not reload over and over."""
    ctx = browser.new_context(service_workers='block')
    page = ctx.new_page()
    navigations = []
    page.on('framenavigated', lambda f: navigations.append(f.url) if f == page.main_frame else None)
    page.goto(f'{plain_server}/dist/resonant.html')
    page.wait_for_function('document.getElementById("err").textContent.length > 0', timeout=30000)
    assert 'shared memory' in page.inner_text('#err') and 'npm run serve' in page.inner_text('#err')
    assert not page.evaluate('crossOriginIsolated')
    page.wait_for_timeout(1500)
    assert len(navigations) == 1, navigations
    ctx.close()
