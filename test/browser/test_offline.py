"""The offline renderer (docs/headless.md) driving GPU voices: the browser here is only a WebGPU device."""


def test_offline_gpu_matches_cpu(page, server):
    page.goto(f'{server}/dist/test/harness.html')
    page.wait_for_function('window.harnessReady')
    score = {'seconds': 0.5, 'kit': {'snare': {}, 'kick': {}, 'bass': {}}, 'events': [
        {'t': 0.1, 'piece': 'snare', 'gesture': 'strike', 'vel': 1},
        {'t': 0.1, 'piece': 'kick', 'gesture': 'strike', 'vel': 1},
        {'t': 0.1, 'piece': 'bass', 'gesture': 'note', 'on': True, 'pitch': 40, 'vel': 0.9},
    ]}
    r = page.evaluate('s => runOffline(s)', score)
    assert not page.errors, page.errors
    assert r['gpu']['unders'] == 0
    for piece, g in r['gpu']['pieces'].items():
        c = r['cpu']['pieces'][piece]
        assert g['backend'] == 'gpu' and c['backend'] == 'cpu', (piece, g, c)
        # at the stroke's time on both engines, and about as loud
        assert 0.1 <= g['onset'] < 0.105, (piece, g)
        assert 0.1 <= c['onset'] < 0.105, (piece, c)
        assert 0.5 < g['rms'] / c['rms'] < 2, (piece, g, c)
