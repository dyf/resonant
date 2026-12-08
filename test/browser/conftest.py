"""Shared fixtures: a static server for the repo, a bundled test harness, and headless Chromium with software WebGPU."""
import functools
import http.server
import os
import pathlib
import subprocess
import threading

import pytest
from playwright.sync_api import sync_playwright

ROOT = pathlib.Path(__file__).resolve().parents[2]
# npm's launcher for esbuild: a shell script, with a .cmd beside it on Windows
ESBUILD = ROOT / 'node_modules' / '.bin' / ('esbuild.cmd' if os.name == 'nt' else 'esbuild')
CHROMIUM_ARGS = ['--enable-unsafe-webgpu', '--use-webgpu-adapter=swiftshader', '--use-angle=swiftshader',
                 '--enable-unsafe-swiftshader', '--autoplay-policy=no-user-gesture-required']


@pytest.fixture(scope='session')
def server():
    assert (ROOT / 'dist' / 'resonant.html').exists(), 'run `npm run build` first'
    out = ROOT / 'dist' / 'test'
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run([str(ESBUILD), str(ROOT / 'test' / 'browser' / 'harness.js'),
                    '--bundle', '--format=iife', f'--outfile={out / "harness.js"}', '--log-level=warning'], check=True)
    (out / 'harness.html').write_text('<!DOCTYPE html><html><body><script src="harness.js"></script></body></html>')
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(ROOT))
    handler.log_message = lambda *a: None
    httpd = http.server.ThreadingHTTPServer(('127.0.0.1', 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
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
