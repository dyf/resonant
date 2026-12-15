"""Shared fixtures: a static server for the repo, and headless Chromium with software WebGPU."""
import functools
import http.server
import pathlib
import threading

import pytest
from playwright.sync_api import sync_playwright

ROOT = pathlib.Path(__file__).resolve().parents[2]
CHROMIUM_ARGS = ['--enable-unsafe-webgpu', '--use-webgpu-adapter=swiftshader', '--use-angle=swiftshader',
                 '--enable-unsafe-swiftshader', '--autoplay-policy=no-user-gesture-required']


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass


class Isolated(Quiet):
    """The headers that make the page cross-origin isolated (shared memory for the mix: docs/native.md, step 11)."""
    def end_headers(self):
        self.send_header('Cross-Origin-Opener-Policy', 'same-origin')
        self.send_header('Cross-Origin-Embedder-Policy', 'require-corp')
        super().end_headers()


def serve(handler):
    assert (ROOT / 'dist' / 'resonant.html').exists(), 'run `npm run build` first'
    httpd = http.server.ThreadingHTTPServer(('127.0.0.1', 0), functools.partial(handler, directory=str(ROOT)))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


@pytest.fixture(scope='session')
def server():
    """The repo, served as npm run serve serves it (isolated)."""
    httpd = serve(Isolated)
    yield f'http://127.0.0.1:{httpd.server_address[1]}'
    httpd.shutdown()


@pytest.fixture(scope='session')
def plain_server():
    """The repo, served without the isolation headers (a static host)."""
    httpd = serve(Quiet)
    yield f'http://127.0.0.1:{httpd.server_address[1]}'
    httpd.shutdown()


@pytest.fixture(scope='session')
def browser():
    with sync_playwright() as p:
        b = p.chromium.launch(args=CHROMIUM_ARGS)
        yield b
        b.close()


@pytest.fixture
def page(browser):
    ctx = browser.new_context(viewport={'width': 1200, 'height': 950})   # a context each: nothing left over from the last test
    pg = ctx.new_page()
    # software WebGPU can still be finishing an earlier test's work, which holds up the next page's load event
    pg.set_default_navigation_timeout(120000)
    pg.errors = []
    pg.on('pageerror', lambda e: pg.errors.append(str(e)))
    # WebGPU reports invalid objects and commands as console warnings; a test must not pass on a kernel that never ran
    pg.on('console', lambda m: pg.errors.append(m.text) if m.type == 'error' or (m.type == 'warning' and 'Invalid' in m.text) else None)
    yield pg
    ctx.close()
