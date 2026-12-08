import { test } from 'node:test';
import assert from 'node:assert/strict';
import { ThreadPool } from '../../src/app/pool.js';
import { placeVoice } from '../../src/app/clock.js';

// The CPU voices' thread pool (src/app/pool.js) with stand-in workers, and Auto's placement (src/app/clock.js)
class FakeWorker {
  constructor() { this.sent = []; this.dead = false; }
  postMessage(m) { this.sent.push(m); }
  terminate() { this.dead = true; }
  /** As the thread would: a voice's report from slot s. */
  report(slot, load) { this.onmessage({ data: { t: 'vis', slot, load } }); }
}
const port = () => new MessageChannel().port2;
const pool = (size) => { const made = []; const p = new ThreadPool({ start: () => { const w = new FakeWorker(); made.push(w); return w; }, bytes: new Uint8Array(1), rate: 48000, size }); return { p, made }; };

test('pool: a thread each while there are threads to spare, then the one with the most room', () => {
  const { p, made } = pool(2);
  const a = p.open(port(), 0.3), b = p.open(port(), 0.3);
  assert.equal(made.length, 2); assert.notEqual(a.thread, b.thread);
  assert.deepEqual(made.map((w) => w.sent[0].t), ['init', 'init']);
  made[0].report(a.slot, 0.7);                       // a turned out busy: the next goes with b
  const c = p.open(port(), 0.2);
  assert.equal(c.thread, b.thread); assert.equal(made.length, 2);
  assert.ok(Math.abs(p.usage().busiest - 0.7) < 1e-9 && Math.abs(p.usage().total - 1.2) < 1e-9);
});

test('pool: messages carry the slot both ways; an emptied thread stops', () => {
  const { p, made } = pool(1);
  const a = p.open(port()), b = p.open(port()), got = [];
  a.onmessage = (e) => got.push(['a', e.data.t]); b.onmessage = (e) => got.push(['b', e.data.t]);
  a.postMessage({ t: 'note', s: 1 });
  assert.deepEqual(made[0].sent.at(-1), { t: 'note', s: 1, slot: a.slot });
  made[0].report(b.slot, 0.1);
  assert.deepEqual(got, [['b', 'vis']]);
  a.terminate(); assert.deepEqual(made[0].sent.at(-1), { t: 'close', slot: a.slot }); assert.ok(!made[0].dead);
  b.terminate(); assert.ok(made[0].dead); assert.equal(p.threads.length, 0);
});

test('pool: a thread that fails takes its voices with it (each told); none at all when workers are refused', () => {
  const { p, made } = pool(1);
  const a = p.open(port()), b = p.open(port()), failed = [];
  a.onerror = () => failed.push('a'); b.onerror = () => failed.push('b');
  made[0].onerror({ message: 'refused' });
  assert.deepEqual(failed, ['a', 'b']); assert.equal(p.threads.length, 0);
  const none = new ThreadPool({ start: () => null, bytes: null, rate: 48000, size: 4 });
  assert.equal(none.open(port()), null);
});

test('auto: the heads on the CPU while it has room, else the GPU; the plates on the GPU; no GPU, all CPU', () => {
  const head = { prefer: 'cpu', cpuCost: 0.3 }, plate = { prefer: 'gpu' };
  assert.equal(placeVoice(head, 'auto', true, () => true), 'cpu');
  assert.equal(placeVoice(head, 'auto', true, () => false), 'gpu');
  assert.equal(placeVoice(plate, 'auto', true, () => true), 'gpu');
  assert.equal(placeVoice(head, 'gpu', true, () => true), 'gpu');
  assert.equal(placeVoice(plate, 'cpu', true, () => false), 'cpu', 'a choice made is kept');
  assert.equal(placeVoice(plate, 'auto', false), 'cpu');
});
