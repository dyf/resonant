import { test } from 'node:test';
import assert from 'node:assert/strict';
import { skip, DrumEngine, drum as twoHeads } from '../engine.js';
import { defaultsFor } from '../../src/instruments/controls.js';
import { kick } from '../../src/instruments/kick.js';
import { tom } from '../../src/instruments/tom.js';
import { maxAbs } from './helpers.js';

/** The kick (or a tom) in the engine, its beater and both mics set. */
function drum(inst = kick) {
  const its = twoHeads(inst.id), ui = defaultsFor(inst), m = its.model(ui), e = new DrumEngine();
  e.setModel(m); e.setBeater(its.beater(ui.hard)); e.setOutside({ front: 1, top: 1 });
  return { m, e };
}

test('a stroke lands where the beater is, and rings the same wherever the runs are cut', { skip }, () => {
  const n = 3000, at = 700;
  const go = (how, cuts) => {
    const { m, e } = drum(), out = [];
    e.run(at); how?.(m, e); e.stroke(1.2);
    for (const c of cuts) out.push(...e.run(c).inside);
    e.close();
    return out;
  };
  const centre = go(null, [n]), edge = go((m, e) => e.setKin(m.strikeWeights(0.6)), [n]);
  assert.ok(maxAbs(centre) > 1 && maxAbs(edge) > 1);
  assert.notDeepEqual(edge, centre);
  assert.deepEqual(go(null, [1, 128, 871, 2000]), centre);
});

test('a held stroke and its release: the beater stays in, then comes back', { skip }, () => {
  const { e } = drum(tom);   // (the kick's foot would lean it on the head again)
  e.stroke(1.5, 40);
  assert.ok(e.holding);
  e.run(4800);
  assert.ok(e.beaterState.Fc > 20, `held: ${e.beaterState.Fc} N`);
  e.release();
  assert.ok(!e.holding);
  e.run(4800);
  assert.equal(e.beaterState.Fc, 0);
  assert.ok(e.beaterState.zb < 0);
  e.close();
});
