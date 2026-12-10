import { test } from 'node:test';
import assert from 'node:assert/strict';
import { VOICES } from '../../src/core/voices.js';
import { kick } from '../../src/instruments/kick.js';
import { guitar } from '../../src/instruments/strings.js';
import { EV_MAX } from '../../src/parts/assembly.js';

// The GPU modal voices' batching (src/core/voices.js GpuModal), against a GPU that only records what it is given
function fakeEnv() {
  const log = { writes: [], batches: [], posts: [] };
  const gpu = {
    name: 'fake', software: false,
    writeModal: (K, name, data, at) => log.writes.push({ name, at, n: data.length }),
    dispatchModal: (K, k, events, how, on) => { if (log.refuse) return false; log.batches.push({ k, events: events.map((e) => ({ name: e.name, at: e.at })), how }); return true; },
  };
  return { log, env: { gpu, audio: { sampleRate: 48000, post: (m) => log.posts.push(m) }, load() {}, changed() {} } };
}
const clock = { rate: 48000, running: true, now: 0, ahead: 0.05, maxBatch: 4096 };

function kickVoice() {
  const { log, env } = fakeEnv(), spec = kick;
  const v = new VOICES.kick.gpu('k', spec, env);
  Object.assign(v, { busy: false, kernel: { st: true, inFlight: 0 }, fs: 48000, ui: {}, model: { M: 4 }, beater: { K: 1 }, gain: 1, lastState: null });
  v.begin();
  return { v, log };
}

test('gpu kick: a stroke lands (writes) and strikes at its sample; a second stroke waits for the next batch', () => {
  const { v, log } = kickVoice(), kin = new Float32Array(4).fill(1);
  v.queue({ at: 100, kind: 'stroke', sV: 1, sHold: 0, kin, top: kin });
  v.queue({ at: 300, kind: 'release' });
  v.queue({ at: 500, kind: 'stroke', sV: 1, sHold: 0, kin, top: kin });
  v.tick(clock);
  assert.equal(log.batches.length, 1);
  assert.equal(log.batches[0].k, 500, 'the batch ends where the second stroke would need the landing tables again');
  assert.deepEqual(log.batches[0].events, [{ name: 'stroke', at: 100 }, { name: 'release', at: 300 }]);
  assert.deepEqual(log.writes.map((w) => w.name), ['okinN', 'otopN']);
  assert.ok(log.batches[0].how.outside && log.batches[0].how.beater);
  v.tick(clock);
  assert.deepEqual(log.batches[1].events, [{ name: 'stroke', at: 0 }]);
  assert.equal(v.events.length, 0);
});

test('gpu voice: a refused batch keeps its events for the next time', () => {
  const { v, log } = kickVoice();
  v.queue({ at: 10, kind: 'release' });
  log.refuse = true; v.tick(clock);
  assert.equal(v.events.length, 1); assert.equal(v.samp, 0);
  log.refuse = false; v.tick(clock);
  assert.equal(v.events.length, 0); assert.deepEqual(log.batches[0].events, [{ name: 'release', at: 10 }]);
});

test('gpu strings: notes on one string go one per batch; a batch holds at most EV_MAX kernel events', () => {
  const { log, env } = fakeEnv(), spec = guitar;
  const v = new VOICES.strings.gpu('g', spec, env);
  const model = { frets: [0, 0, 0, 0, 0, 0], betas: [0, 0, 0, 0, 0, 0], Ns: [1, 1, 1, 1, 1, 1], opts: {} };
  Object.assign(v, { busy: false, kernel: { st: true, inFlight: 0 }, fs: 48000, model, loud: 1 });
  v.begin();
  v.lower = (e, off) => ({ writes: [], events: Array.from({ length: v.cost(e) }, () => ({ name: e.kind, at: off })) });
  v.queue({ at: 50, kind: 'note', s: 0 }); v.queue({ at: 60, kind: 'note', s: 1 }); v.queue({ at: 70, kind: 'note', s: 0 });
  v.tick(clock);
  assert.equal(log.batches[0].k, 70, 'string 0 again: next batch');
  assert.equal(log.batches[0].events.length, 6);
  for (let s = 0; s < 6; s++) v.queue({ at: v.samp + 1 + s, kind: 'note', s });
  v.tick(clock);
  const n = log.batches[1].events.length;
  assert.ok(n <= EV_MAX, `${n} events`);
});
