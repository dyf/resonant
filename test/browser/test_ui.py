"""Smoke test of the built page: engines, instruments, shapes, grid size, and the dev benchmark."""
import re
import time

import pytest


def set_grid(page, G):
    page.evaluate('G => { const s = document.getElementById("gridsz"); s.value = G; s.dispatchEvent(new Event("change")); }', G)


def wait_status(page, text, timeout=60000):
    try:
        page.wait_for_function('t => document.getElementById("stat").textContent.includes(t)', arg=text, timeout=timeout)
    except Exception:
        raise AssertionError(f'status never showed {text!r}; it reads {page.inner_text("#stat")!r}; errors {page.errors}')


def centre(page):
    page.evaluate('scrollTo(0, 0)')                      # clicking a control lower in the panel scrolls the page
    b = page.locator('#fig').bounding_box()
    return b['x'] + b['width'] / 2, b['y'] + b['height'] / 2


def test_page_plays_on_both_engines(page, server):
    page.goto(f'{server}/dist/resonant.html#view=piece&engine=gpu')
    wait_status(page, 'Drum on the GPU')
    cx, cy = centre(page)
    page.mouse.click(cx + 60, cy - 30)                     # first hit starts audio
    page.click('#engine button[data-v=cpu]')
    wait_status(page, 'Drum on the CPU')
    page.mouse.click(cx - 40, cy + 20)
    page.wait_for_function('document.getElementById("gpuPct").textContent.includes("%")', timeout=20000)
    assert page.inner_text('#mTitle').startswith('CPU load')
    # the round drum's fundamental has a formula (from its parameters by name, not the kernel's block)
    page.wait_for_function('/^\\d+ Hz$/.test(document.getElementById("hz").textContent)', timeout=10000)

    page.click('#shape button[data-v=heart]')
    wait_status(page, '1,8')                                # heart has fewer cells than the round drum
    assert page.inner_text('#hz') == 'By ear'
    set_grid(page, 96)
    wait_status(page, '96×96')
    page.click('#inst button[data-v=crash]')
    # software WebGPU can't run the crash kernel at a useful speed; keep the cymbal linear for the GPU leg below
    page.evaluate('() => { const w = document.getElementById("wash"); w.value = 0; w.dispatchEvent(new Event("input")); }')
    wait_status(page, 'Crash on the CPU')
    assert page.inner_text('#hz') == 'No pitch'
    assert page.is_visible('#shapeGrp') and page.is_visible('#washGrp')   # (its Kind: a crash or a ride)
    set_grid(page, 40)
    wait_status(page, '40×40')
    page.mouse.click(cx + 40, cy - 40)
    page.click('#engine button[data-v=gpu]')
    wait_status(page, 'Crash on the GPU', timeout=120000)  # software WebGPU compiles slowly
    page.click('#inst button[data-v=drum]')
    wait_status(page, 'Drum on the GPU', timeout=120000)
    assert '96×96' not in page.inner_text('#stat'), 'each engine remembers its own grid size'
    assert not page.errors, page.errors


def test_simulation_rate_and_step_count_changes(page, server):
    page.goto(f'{server}/dist/resonant.html#view=piece&engine=gpu')
    wait_status(page, 'Drum on the GPU')
    cx, cy = centre(page)
    page.mouse.click(cx + 60, cy - 30)
    page.click('#rate button[data-v="40000"]')
    wait_status(page, '40,000 steps a second')               # the drum takes one step per sample
    page.mouse.click(cx - 30, cy + 10)
    page.click('#inst button[data-v=crash]')
    page.evaluate('() => { const w = document.getElementById("wash"); w.value = 0; w.dispatchEvent(new Event("input")); }')
    page.click('#engine button[data-v=cpu]')
    wait_status(page, 'Crash on the CPU')
    # the grid the cymbal was tuned on: there its steps per sample follow thickness (a coarser one's plate is softer
    # per cell and needs the fewest, 2, at any)
    page.evaluate('() => { const g = document.getElementById("gridsz"); g.value = 64; g.dispatchEvent(new Event("change")); }')
    wait_status(page, '64×64')
    page.mouse.click(cx + 40, cy - 40)
    for t in (1, 0, 0.4):                                     # thickness changes the steps per sample while it rings
        page.evaluate('t => { const w = document.getElementById("tension"); w.value = t; w.dispatchEvent(new Event("input")); }', t)
        page.wait_for_timeout(300)
    wait_status(page, '280,000 steps a second')               # 7 steps per 40 kHz sample at thickness 0.4
    page.click('#engine button[data-v=gpu]')
    wait_status(page, 'Crash on the GPU', timeout=120000)
    page.mouse.click(cx + 40, cy - 40)
    for t in (1, 0.4):
        page.evaluate('t => { const w = document.getElementById("tension"); w.value = t; w.dispatchEvent(new Event("input")); }', t)
        page.wait_for_timeout(500)
    assert not page.errors, page.errors


def test_production_page_has_no_benchmark(page, server):
    page.goto(f'{server}/dist/resonant.html#bench', timeout=180000)   # software WebGPU may still be finishing the last test's work
    wait_status(page, 'Drum on the')
    page.wait_for_timeout(1500)
    assert page.locator('pre').count() == 0
    assert not page.errors, page.errors


def test_dev_benchmark_runs(page, server):
    page.goto(f'{server}/dist/resonant-dev.html#engine=gpu&bench')
    page.wait_for_function('() => { const p = document.querySelector("pre"); return p && /^(done|failed)/m.test(p.textContent); }', timeout=300000)
    text = page.inner_text('pre')
    for line in ['Drum GPU full', 'Drum CPU', 'Cymbal GPU crash', 'Cymbal GPU no wash', 'Cymbal CPU', 'Kick CPU', 'Snare CPU', 'Guitar CPU', 'Piano CPU',
                 'Whole band, no GPU']:
        assert line in text, text
    assert 'SILENT' not in text, text                      # (the bass and guitar were struck, not played, and timed at rest)
    # each rate is the one simulated (it was the page's 48 kHz throughout), as the voice says it ran
    for piece in ('Cymbal', 'Hi-hat'):
        for fs in (48, 40):
            assert re.search(rf'{piece} CPU at {fs} kHz, \d+ steps/sample at {fs} kHz', text), text
    assert not page.errors, page.errors


def test_kit_plays_together(page, server):
    """The kit's keys play every instrument at once on the CPU engine; each keeps its own settings; quiet voices sleep."""
    page.goto(f'{server}/dist/resonant.html#view=piece&engine=gpu')
    wait_status(page, 'Drum on the GPU')
    page.click('#engine button[data-v=cpu]')
    wait_status(page, 'Drum on the CPU')
    cx, cy = centre(page)
    page.mouse.click(cx + 60, cy - 30)                     # first hit starts audio
    page.evaluate('() => { const w = document.getElementById("tension"); w.value = 0.8; w.dispatchEvent(new Event("input")); }')
    for key in ['j', 'l', 'Semicolon', 'k', 'j', 'l']:
        page.keyboard.press(key)
        page.wait_for_timeout(400)
    assert 'Drum on the CPU' in page.inner_text('#stat')   # the keys don't change what's on show
    page.click('#inst button[data-v=kick]')
    wait_status(page, 'Kick on the CPU')
    assert page.input_value('#tension') == '0.58'          # the kick's own tuning, not the drum's
    page.click('#inst button[data-v=drum]')
    wait_status(page, 'Drum on the CPU')
    assert page.input_value('#tension') == '0.8'
    page.wait_for_timeout(3000)                            # everything rings down, then sleeps
    page.wait_for_function('document.getElementById("mTitle").textContent.includes("asleep")', timeout=20000)
    page.keyboard.press('k')
    page.wait_for_timeout(500)
    assert not page.errors, page.errors


def test_midi_connect_reports(page, server):
    """Connect builds the whole kit and says what it found (here: no MIDI device, or no permission)."""
    page.goto(f'{server}/dist/resonant.html#view=piece&engine=gpu')
    wait_status(page, 'Drum on the GPU')
    page.click('#engine button[data-v=cpu]')
    wait_status(page, 'Drum on the CPU')
    page.click('#midi')
    page.wait_for_function('document.getElementById("midiStat").textContent.includes("MIDI")', timeout=30000)
    page.keyboard.press('j'); page.keyboard.press('l'); page.wait_for_timeout(500)
    assert not page.errors, page.errors


def kit_on_cpu(page, url):
    page.goto(url)
    wait_status(page, 'Drum on the GPU')
    page.click('#engine button[data-v=cpu]')
    wait_status(page, 'Drum on the CPU')
    cx, cy = centre(page)
    page.mouse.click(cx + 60, cy - 30)                     # first hit starts audio
    page.wait_for_timeout(1500)
    page.evaluate('kitPeaks()')
    for key in ['j', 'k', 'l', 'Semicolon', 'Quote', 'u', 'i', 'o']:
        page.keyboard.press(key)
    # until each has been heard (but the drum on show, which has no key): a slow machine (CI) plays them late
    peaks = {}
    for _ in range(100):
        page.wait_for_timeout(100)
        for inst, p in page.evaluate('kitPeaks()').items():
            peaks[inst] = {**p, 'peak': max(p['peak'], peaks.get(inst, p)['peak'])}
        if all(p['peak'] > 1e-4 for inst, p in peaks.items() if inst != 'drum'):
            break
    assert not page.inner_text('#err'), page.inner_text('#err')
    return peaks


def test_cpu_voices_in_threads(page, server):
    """On the CPU engine each instrument simulates in a worker thread of its own, heard through the worklet."""
    peaks = kit_on_cpu(page, f'{server}/dist/resonant.html#view=piece&engine=gpu')
    assert set(peaks) == {'drum', 'kick', 'snare', 'tom1', 'tom2', 'floor', 'hihat', 'crash', 'ride'}, peaks
    for inst, p in peaks.items():
        assert p['where'].startswith('WebAssembly in a thread'), (inst, p)
        assert inst == 'drum' or p['peak'] > 1e-4, (inst, p)   # the drum on show has no key
    # a thread each when the pool has one per voice (src/app/pool.js: the cores less two, at most 12), else some share
    # (which ones goes by what each measures: beside heavy cymbals the drum may have one to itself)
    pool = page.evaluate('Math.max(1, Math.min(12, (navigator.hardwareConcurrency ?? 4) - 2))')
    shared = [inst for inst, p in peaks.items() if 'thread shared with' in p['where']]
    assert bool(shared) == (pool < len(peaks)), (pool, peaks)
    assert not page.errors, page.errors


def test_cpu_voices_without_threads(page, server):
    """With worker threads off (as in frames that refuse them) the voices simulate in the audio thread instead."""
    peaks = kit_on_cpu(page, f'{server}/dist/resonant.html#view=piece&engine=gpu&threads=0')
    for inst, p in peaks.items():
        assert p['where'] == 'WebAssembly in the audio thread', (inst, p)
        assert inst == 'drum' or p['peak'] > 1e-4, (inst, p)
    assert not page.errors, page.errors


def test_snare_wires_throw_off(page, server):
    """The snare shows its own controls; throwing the snares off and on rebuilds nothing and keeps it playing. (On the
    CPU even where the grids are on the GPU: it has no GPU engine.)"""
    page.goto(f'{server}/dist/resonant.html#view=piece&engine=gpu')
    wait_status(page, 'Drum on the GPU')
    page.click('#inst button[data-v=snare]')
    wait_status(page, 'Snare on the CPU', timeout=120000)
    assert page.is_visible('#snaresGrp') and page.is_visible('#wiresGrp') and page.is_hidden('#shapeGrp')
    cx, cy = centre(page)
    page.mouse.click(cx + 30, cy - 10)
    page.click('#snares button[data-v="0"]')
    page.mouse.click(cx + 30, cy - 10)
    page.click('#snares button[data-v="1"]')
    page.evaluate('() => { const w = document.getElementById("wires"); w.value = 0.9; w.dispatchEvent(new Event("input")); }')
    page.mouse.click(cx + 30, cy - 10)
    page.wait_for_timeout(500)
    assert 'Snare on the CPU' in page.inner_text('#stat')
    assert not page.errors, page.errors


def test_auto_places_each_instrument(page, server):
    """Auto (the default) runs the heads on CPU threads and the plates on the GPU; keys play each where it is.
    (On a machine with cores to spare: Auto places by the CPU's budget, and this one has two.)"""
    page.add_init_script("Object.defineProperty(Navigator.prototype, 'hardwareConcurrency', { get: () => 8 })")
    page.goto(f'{server}/dist/resonant.html#view=piece')
    wait_status(page, 'Drum on the CPU')
    assert page.get_attribute('#engine button[data-v=auto]', 'aria-pressed') == 'true'
    cx, cy = centre(page)
    page.mouse.click(cx + 60, cy - 30)                     # starts audio
    page.wait_for_timeout(1500)
    page.evaluate('kitPeaks()')
    for key in ['k', 'j']:
        page.keyboard.press(key)
    page.wait_for_timeout(1000)
    peaks = page.evaluate('kitPeaks()')
    for i in ['snare', 'kick']:
        assert peaks[i]['where'].startswith('WebAssembly in a thread') and peaks[i]['peak'] > 1e-3, (i, peaks[i])
    # software WebGPU shares the CPU with the threads: the plate on the GPU is checked on its own
    page.click('#inst button[data-v=crash]')
    page.evaluate('() => { const w = document.getElementById("wash"); w.value = 0; w.dispatchEvent(new Event("input")); }')
    wait_status(page, 'Crash on the GPU', timeout=120000)
    assert not page.inner_text('#err') and not page.errors, (page.inner_text('#err'), page.errors)


@pytest.mark.parametrize('inst', ['bass', 'guitar'])
def test_strings_play(page, server, inst):
    """A string instrument on show: a click on a string at a fret plays it; keys play notes (the bass) or strum
    chords (the guitar); its strings are drawn moving."""
    page.goto(f'{server}/dist/resonant.html#view=piece&engine=cpu')
    wait_status(page, 'Drum on the')
    page.click(f'#inst button[data-v={inst}]')
    name = inst.capitalize()
    wait_status(page, f'{name} on the CPU', timeout=120000)
    assert 'Click a string' in page.inner_text('#hint')
    page.evaluate('scrollTo(0, 0)')                      # the picker's click scrolled the page
    box = page.locator('#fig').bounding_box()
    # the second string from the bottom at about the fifth fret (draw.js stringGeometry)
    n = 4 if inst == 'bass' else 6
    gap = min(box['height'] * 0.36 / n, 34)
    top = box['height'] * 0.5 - gap * (n - 1) / 2
    page.mouse.move(box['x'] + box['width'] * 0.3, box['y'] + top + (n - 2) * gap)
    page.mouse.down(); page.wait_for_timeout(300); page.mouse.up()
    # the first click starts the sound, and every voice is made again for it
    page.wait_for_function(f'() => {{ const v = kitVoices.get("{inst}"); return v && !v.busy; }}', timeout=120000)
    page.wait_for_timeout(1000)
    page.evaluate('kitPeaks()')
    key = 'z' if inst == 'bass' else '1'
    page.keyboard.down(key); page.wait_for_timeout(400); page.keyboard.up(key)
    late = time.monotonic() + 60
    while True:
        page.wait_for_timeout(800)
        peaks = page.evaluate('kitPeaks()')
        if peaks[inst]['peak'] > 1e-3 or time.monotonic() > late:
            break
    did = page.evaluate('i => { const { timings, load, asleep } = kitVoices.get(i).refresh().info; return { timings, load, asleep }; }', inst)
    assert peaks[inst]['peak'] > 1e-3, (peaks[inst], did)   # (timings: the batches done)
    assert peaks[inst]['where'].startswith('WebAssembly in a thread'), peaks[inst]
    note = page.inner_text('#note') + page.inner_text('#hz')
    assert ('E1' in note or 'string' in note) if inst == 'bass' else 'E5' in note, note
    assert not page.inner_text('#err') and not page.errors, (page.inner_text('#err'), page.errors)


def test_piano_plays(page, server):
    """The piano on show: a click on a key plays it, and dragging along the keys plays them one after another; the letters
    play it; a note let go is damped, and rings on with the space bar down or a pedal's button on."""
    page.goto(f'{server}/dist/resonant.html#view=piece&engine=cpu')
    wait_status(page, 'Drum on the')
    page.click('#inst button[data-v=piano]')
    wait_status(page, 'Piano on the CPU', timeout=120000)
    assert 'Space is the right pedal' in page.inner_text('#hint')
    page.keyboard.press('q')                               # starts audio
    page.wait_for_function('() => { const v = kitVoices.get("piano"); return v && !v.busy; }', timeout=120000)
    page.wait_for_timeout(1500)

    def peak(ms=250):
        page.evaluate('kitPeaks()')
        page.wait_for_timeout(ms)
        return page.evaluate('kitPeaks()')['piano']['peak']
    down = '[...(kitVoices.get("piano").refresh().keys?.u ?? [])].flatMap((d, i) => d ? [i + 21] : [])'
    page.keyboard.down('q'); page.keyboard.down('2')
    held = peak()
    assert page.evaluate(down) == [60, 61]
    page.keyboard.up('q'); page.keyboard.up('2')
    page.wait_for_timeout(1200)
    damped = peak()
    assert held > 1e-2 and damped < held / 20, (held, damped)
    page.keyboard.down('Space')
    page.keyboard.press('q')
    page.wait_for_timeout(1200)
    rings = peak()
    page.keyboard.up('Space')
    page.wait_for_timeout(1200)
    assert rings > 5 * damped and peak() < rings / 4, (rings, damped)
    # along the white keys with the pointer (keyboard.js wholeKeyboard), the first of them middle C
    page.evaluate('scrollTo(0, 0)')
    box = page.locator('#fig').bounding_box()
    w = box['width'] * .96
    h = min(box['height'] * .6, w * .24)
    x, y = box['x'] + (box['width'] - w) / 2 + w * 23.5 / 52, box['y'] + (box['height'] - h) / 2 + h * .93
    page.mouse.move(x, y); page.mouse.down(); page.wait_for_timeout(250)
    assert page.evaluate(down) == [60]
    page.mouse.move(x + w / 52, y); page.wait_for_timeout(250)
    assert page.evaluate(down) == [62]
    page.mouse.up(); page.wait_for_timeout(250)
    assert page.evaluate(down) == []
    page.click('#sustain')
    assert page.get_attribute('#sustain', 'aria-pressed') == 'true'
    assert not page.inner_text('#err') and not page.errors, (page.inner_text('#err'), page.errors)


def test_guitar_chords_and_scratch(page, server):
    """The guitar's number keys: another set of chords, moved up the neck; S scratches the last chord's strings, a
    click that is over while the chord still rings; a chord let go doesn't stop the one that replaced it."""
    page.goto(f'{server}/dist/resonant.html#view=piece&engine=cpu')
    wait_status(page, 'Drum on the')
    page.click('#inst button[data-v=guitar]')
    wait_status(page, 'Guitar on the CPU', timeout=120000)
    page.keyboard.press('1')                               # starts audio
    page.wait_for_function('() => { const v = kitVoices.get("guitar"); return v && !v.busy; }', timeout=120000)
    page.wait_for_timeout(1500)

    def after(keys_down, keys_up=()):
        """the guitar's loudest sample from 0.5 to 0.8 s after the keys go down"""
        for k in keys_down:
            page.keyboard.down(k)
        for k in keys_up:
            page.keyboard.up(k)
        page.wait_for_timeout(500)
        page.evaluate('kitPeaks()')
        page.wait_for_timeout(300)
        return page.evaluate('kitPeaks()')['guitar']['peak']

    page.click('#chordSet button[data-v=funk]')
    page.locator('#neck').fill('2')
    assert 'guitar chords (Bm7 B7 E9 F♯9 B9 Bm G D A F♯m;' in page.inner_text('#keys')
    ring = after(['3'])
    assert page.inner_text('#hz') == 'E9' and page.inner_text('#note') == 'chord, x 7 6 7 7 7'
    scratch = after(['s'])                                 # the chord's key still down: its strings are stopped
    assert page.inner_text('#note') == 'scratch, x 7 6 7 7 7'
    page.keyboard.up('3'); page.keyboard.up('s')
    assert ring > 1e-3 and scratch < ring / 10, (ring, scratch)
    page.evaluate('kitPeaks()')
    page.keyboard.press('s')
    page.wait_for_timeout(400)
    assert page.evaluate('kitPeaks()')['guitar']['peak'] > 1e-3, 'the scratch is heard'
    assert after(['1', '2'], ['1']) > ring / 10, 'the second chord rings on'
    page.keyboard.up('2')
    assert not page.errors, page.errors


def test_held_keys_are_let_go(page, server):
    """Ctrl+F is the browser's search, not the hi-hat's foot; and the foot held as another window takes the keys comes up"""
    page.goto(f'{server}/dist/resonant.html#view=piece&engine=cpu')
    wait_status(page, 'Drum on the')
    page.click('#inst button[data-v=hihat]')
    wait_status(page, 'Hi-hat on the CPU', timeout=120000)
    foot = lambda: page.get_attribute('#foot', 'aria-pressed')
    page.keyboard.down('Control'); page.keyboard.down('f')
    assert foot() == 'false'
    page.keyboard.up('f'); page.keyboard.up('Control'); page.keyboard.down('f')
    assert foot() == 'true'
    page.evaluate("window.dispatchEvent(new Event('blur'))")
    assert foot() == 'false'
    page.keyboard.up('f')
    assert not page.errors, page.errors


def test_songs(page, server):
    """A song played live: every piece it uses sounds, its settings show while it plays and go back after; Stop stops
    it; a score of one's own opens, and one with a mistake says what is wrong."""
    page.goto(f'{server}/dist/resonant.html#engine=cpu')
    page.wait_for_function('kitTiles().length === 11 && kitVoices.size >= 11', timeout=120000)
    stat, play = (lambda: page.inner_text('#songStat')), page.locator('#play')
    pedal = "kitVoices.get('hihat').ui.pedal"
    was = page.evaluate(pedal)
    page.select_option('#song', 'rock')
    play.click()                                           # starts the sound too
    page.wait_for_function('songPlayer.playing', timeout=60000)
    assert play.inner_text() == 'Stop' and page.evaluate(pedal) == 0.85
    page.evaluate('kitPeaks()')
    heard(page, ['hihat', 'guitar', 'snare', 'kick', 'bass'])
    assert ' of 0:' in stat(), stat()
    play.click()
    assert play.inner_text() == 'Play' and page.evaluate(pedal) == was
    for _ in range(60):                                    # let go: the strings fall silent
        page.evaluate('kitPeaks()')
        page.wait_for_timeout(500)
        peaks = page.evaluate('kitPeaks()')
        if peaks['bass']['peak'] < 0.02 and peaks['guitar']['peak'] < 0.02:
            break
    else:
        raise AssertionError(peaks)

    def open_score(text):
        page.set_input_files('#songFile', {'name': 'mine.txt', 'mimeType': 'text/plain', 'buffer': text.encode()})
    open_score('resonant 2\nbar 1/4 120\nsnare X.x.\nbass E1! - . E9')
    page.wait_for_function('document.querySelector("#songStat").classList.contains("bad")')
    assert 'bass' in stat() and play.inner_text() == 'Play', stat()
    open_score('resonant 2\nbar 1/4 120\nsnare X.x.\nbass E1! - . E1')
    page.wait_for_function('songPlayer.playing', timeout=60000)
    page.wait_for_function('!songPlayer.playing', timeout=20000)      # to its end by itself
    assert play.inner_text() == 'Play' and page.input_value('#song') == 'file'
    assert not page.errors, page.errors


def test_room(page, server):
    """The room is heard in what the page sends out: after a snare stroke has died away, a hall still sounds. Its controls
    set it; a song's room shows while it plays and goes back after."""
    page.add_init_script("""const connect = AudioNode.prototype.connect;
      AudioNode.prototype.connect = function (to, ...more) {
        if (to === this.context.destination) { window.out = this.context.createAnalyser(); window.out.fftSize = 8192; connect.call(this, window.out); }
        return connect.call(this, to, ...more);
      };""")
    page.goto(f'{server}/dist/resonant.html#engine=cpu')
    page.wait_for_function('kitTiles().length === 11 && kitVoices.size >= 11', timeout=120000)
    loud = """() => { const x = new Float32Array(out.fftSize); out.getFloatTimeDomainData(x); return Math.sqrt(x.reduce((s, v) => s + v * v, 0) / x.length); }"""

    def after(ms):
        page.keyboard.press('k')
        page.wait_for_timeout(ms)
        return page.evaluate(loud)
    page.keyboard.press('k')                               # starts the sound
    page.wait_for_function('window.out !== undefined', timeout=60000)
    page.wait_for_timeout(3000)
    assert not page.is_visible('#roomControls')
    dry = min(after(1000) for _ in range(3))
    page.click('#roomOn button[data-v="1"]')
    assert page.is_visible('#roomControls') and 'Echoes last about' in page.inner_text('#roomStat')
    studio = page.inner_text('#roomStat')
    for k, v in (('length', 0.9), ('width', 0.8), ('height', 0.8), ('distance', 0.6)):
        page.evaluate('([k, v]) => { const e = document.getElementById(`room-${k}`); e.value = v; e.dispatchEvent(new Event("input")); }', [k, v])
    for k in ('walls', 'floor', 'ceiling'):
        page.select_option(f'#room-{k}', 'brick')
    hall = page.inner_text('#roomStat')
    assert hall != studio, hall
    assert after(1000) > 5 * dry + 1e-4, (dry, 'the hall does not echo')
    page.set_input_files('#songFile', {'name': 'mine.txt', 'mimeType': 'text/plain', 'buffer': b'resonant 2\nset room walls=carpet\nbar 1/4 120\nsnare X\n'})
    page.wait_for_function('songPlayer.playing', timeout=60000)
    assert page.input_value('#room-walls') == 'carpet' and page.inner_text('#room-length-m') == '6 m'
    page.wait_for_function('!songPlayer.playing', timeout=20000)
    assert page.input_value('#room-walls') == 'brick' and page.inner_text('#roomStat') == hall
    page.click('#roomOn button[data-v="0"]')
    assert not page.is_visible('#roomControls')
    page.wait_for_timeout(1500)
    assert after(1000) < 3 * dry + 1e-4, 'the room is still heard'
    assert not page.errors, page.errors


def test_cpu_voices_share_threads(page, server):
    """With fewer cores than voices (here: one thread to spare), CPU voices share the pool's threads, and each
    still plays: a thread holds several voices, each in its own slot."""
    page.add_init_script("Object.defineProperty(Navigator.prototype, 'hardwareConcurrency', { get: () => 3 })")
    page.goto(f'{server}/dist/resonant.html#view=piece&engine=cpu')
    wait_status(page, 'Drum on the CPU')
    cx, cy = centre(page)
    page.mouse.click(cx + 60, cy - 30)                     # starts audio
    page.wait_for_timeout(1500)
    page.evaluate('kitPeaks()')
    for key in ['k', 'j', 'u']:
        page.keyboard.press(key)
    page.wait_for_timeout(1500)
    peaks = page.evaluate('kitPeaks()')
    usage = page.evaluate('cpuUsage()')
    assert usage['size'] == 1 and usage['threads'] == 1, usage
    for i in ['snare', 'kick']:
        assert peaks[i]['where'].startswith('WebAssembly in a thread shared with') and peaks[i]['peak'] > 1e-3, (i, peaks[i])
    assert not page.errors, page.errors


def heard(page, pieces, timeout=60):
    """Wait until each piece has sounded since kitPeaks() was last asked: on a machine too slow for real time (CI: ten
    pieces on one thread) a stroke can come seconds late."""
    peaks = {}
    for _ in range(timeout * 5):
        for p, v in page.evaluate('kitPeaks()').items():
            peaks[p] = max(peaks.get(p, 0), v['peak'])
        if all(peaks.get(p, 0) > 1e-3 for p in pieces):
            return
        page.wait_for_timeout(200)
    raise AssertionError(f'not heard in {timeout} s: {[p for p in pieces if peaks.get(p, 0) <= 1e-3]} of {peaks}; '
                         f'Auto: {page.auto or "nothing"}; usage {page.evaluate("cpuUsage()")}')


@pytest.mark.parametrize('piece', ['snare', 'bass'])
def test_a_rebuild_keeps_what_is_not_yet_played(page, server, piece):
    """A gesture is sent ahead of its time: on a machine too slow for real time (CI), seconds ahead. A rebuild before
    it is due (Auto making a grid smaller or larger, moving a voice, lowering the rate; or a control) starts a new
    simulation, and it must still sound on it. It was lost: test_kit_view, on CI, heard every piece but the snare.
    The snare: a stroke, then its bottom head to 4 kHz. The bass: a note held for a second, then built again as Auto does.
    Played once, not twice either: as loud as the same gesture without a rebuild.
    (The CPU: on the GPU a stroke timed seconds past the output delay is not heard even without a rebuild.)"""
    page.goto(f'{server}/dist/resonant.html#engine=cpu')
    page.wait_for_function('kitTiles().length === 11 && kitVoices.size >= 11', timeout=120000)
    assert page.evaluate(f'kitVoices.get("{piece}").backend') == 'cpu'
    box = page.locator('#fig').bounding_box()
    crash = next(t for t in page.evaluate('kitTiles()') if t['piece'] == 'crash')
    page.mouse.click(box['x'] + crash['x'], box['y'] + crash['y'])   # starts audio
    page.wait_for_function('kitVoices.get("snare").band.env.audio?.ready === true', timeout=30000)
    page.wait_for_timeout(2500)                            # the click's stroke has died away
    play = """async ([piece, rebuild]) => {
      const band = kitVoices.get(piece).band, a = band.env.audio, size = () => kitVoices.get(piece).size;
      let rebuilt = false, other = null;
      // the last play's ring died away first (a rebuild keeps it), or it would pass for this one
      for (let i = 0, quiet = 0; i < 100 && quiet < 3; i++) {
        await new Promise((r) => setTimeout(r, 150));
        quiet = (await kitPeaks())[piece].peak < 1e-3 ? quiet + 1 : 0;
      }
      const t = a.now + 1.5;
      if (piece === 'snare') {
        await band.perform(piece, { gesture: 'strike', u: [0.1, 0.1], vel: 1, at: t });
        if (rebuild) {   // before it is due, at a size it isn't (a slow machine's Auto may have it at 4, and may put its own back after)
          other = size() === 4 ? 6 : 4;
          await band.set(piece, { gridSize: { cpu: other } });
          rebuilt = size() === other;
        }
      } else {
        await band.perform(piece, { gesture: 'note', on: true, pitch: 40, vel: 0.9, at: t });
        await band.perform(piece, { gesture: 'note', on: false, pitch: 40, at: t + 1 });
        if (rebuild) await band.build(piece);                               // rebuilt before either is due
      }
      let peak = 0;   // until it has sounded and rung for a while
      for (let i = 0, heard = -1; i < 60 && (heard < 0 || i < heard + 8); i++) {
        await new Promise((r) => setTimeout(r, 150));
        rebuilt ||= size() === other;
        peak = Math.max(peak, (await kitPeaks())[piece].peak);
        if (heard < 0 && peak > 1e-2 && a.now >= t) heard = i;
      }
      return { rebuilt, other, after: size(), peak };
    }"""
    alone = page.evaluate(play, [piece, False])
    out = page.evaluate(play, [piece, True])
    if piece == 'snare':
        assert out['rebuilt'], out
    assert alone['peak'] > 0.05, alone
    # sounded on the new simulation (lost: ~0), once (twice: about double)
    assert 0.6 * alone['peak'] < out['peak'] < 1.5 * alone['peak'], (alone, out)
    assert not page.errors, page.errors


def test_page_says_what_the_cpu_cannot_play(page, server):
    """Without a GPU the hi-hat takes nearly all of a fast computer's thread, and has no smaller grid: where that is too much the page says so, and
    leaves the kit's simulation rate alone, which could not save it."""
    page.goto(f'{server}/dist/resonant.html#engine=cpu')
    page.wait_for_function('kitTiles().length === 11 && kitVoices.size >= 11', timeout=120000)
    assert page.locator('#cant').is_hidden()
    box = page.locator('#fig').bounding_box()
    hat = next(t for t in page.evaluate('kitTiles()') if t['piece'] == 'hihat')
    for _ in range(60):
        page.mouse.click(box['x'] + hat['x'], box['y'] + hat['y'])
        if page.locator('#cant').is_visible():
            break
        page.wait_for_timeout(500)
    if page.locator('#cant').is_hidden():
        assert page.evaluate('kitVoices.get("hihat").cpuLoad') < 0.95, page.auto
        pytest.skip('this computer plays the hi-hat on one thread')
    assert 'Hi-hat' in page.locator('#cant').inner_text()
    assert not any('Hi-hat' in line and 'rate goes' in line for line in page.auto), page.auto
    assert not page.errors, page.errors


def test_kit_view(page, server):
    """The whole kit at once (the default view): every piece drawn and built; a click plays the piece under it and
    shows its controls and stays in the kit, even clicked twice; a click on its name shows that piece alone, and the
    view switch comes back."""
    page.goto(f'{server}/dist/resonant.html#engine=cpu')
    assert page.get_attribute('#layout button[data-v=kit]', 'aria-pressed') == 'true'
    page.wait_for_function('kitTiles().length === 11 && kitVoices.size >= 11', timeout=120000)
    box = page.locator('#fig').bounding_box()
    tiles = {t['piece']: (box['x'] + t['x'], box['y'] + t['y']) for t in page.evaluate('kitTiles()')}
    page.mouse.click(*tiles['snare'])                     # first click starts audio
    page.wait_for_timeout(1500)
    page.mouse.click(*tiles['kick'])
    wait_status(page, 'Kick on the CPU')
    assert page.get_attribute('#inst button[data-v=kick]', 'aria-pressed') == 'true'
    page.evaluate('kitPeaks()')
    for p in ['snare', 'tom1', 'bass']:
        page.mouse.click(*tiles[p])
        page.wait_for_timeout(150)
    heard(page, ['snare', 'tom1', 'bass'])
    assert page.get_attribute('#inst button[data-v=bass]', 'aria-pressed') == 'true'
    page.mouse.dblclick(*tiles['floor'])                  # playing it fast is playing, not opening it
    wait_status(page, 'Floor on the CPU')
    page.wait_for_timeout(300)
    assert page.get_attribute('#layout button[data-v=kit]', 'aria-pressed') == 'true'
    name = next(t['name'] for t in page.evaluate('kitTiles()') if t['piece'] == 'floor')
    page.mouse.move(box['x'] + name['x'], box['y'] + name['y'])
    page.wait_for_function('document.getElementById("fig").style.cursor === "pointer"')
    page.mouse.click(box['x'] + name['x'], box['y'] + name['y'])
    assert page.get_attribute('#layout button[data-v=piece]', 'aria-pressed') == 'true'
    page.evaluate('scrollTo(0, 0)')
    page.click('#layout button[data-v=kit]')
    page.wait_for_function('document.querySelector("#layout [data-v=kit]").getAttribute("aria-pressed") === "true"')
    assert not page.errors, page.errors
