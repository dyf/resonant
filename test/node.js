/**
 * The Node tests in parts that take about as long (docs/development.md): node runs a part's files at the same time.
 *
 *   node test/node.js [--part 2/3]      test/unit and test/runtime, or one of 3 parts; together they are every file
 *
 * SECONDS: what the long files took on GitHub's machines (any other counts as 2). On GitHub, a file that takes much
 * longer is named at the end.
 */
import { appendFileSync, globSync } from 'node:fs';
import { availableParallelism } from 'node:os';
import { dirname, join, relative } from 'node:path';
import { run } from 'node:test';
import { spec } from 'node:test/reporters';
import { fileURLToPath } from 'node:url';

const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..');
const SECONDS = {
  'test/unit/references.test.js': 245, 'test/runtime/session-long.test.js': 220, 'test/runtime/engine.test.js': 130, 'test/unit/hihat.test.js': 120,
  'test/runtime/wire.test.js': 100, 'test/runtime/grid.test.js': 100, 'test/unit/headless.test.js': 90, 'test/runtime/session.test.js': 85,
  'test/runtime/sim.test.js': 70, 'test/unit/kick.test.js': 50, 'test/unit/cpu.test.js': 45, 'test/runtime/wgsl.test.js': 23, 'test/unit/bass.test.js': 23,
  'test/runtime/core.test.js': 22, 'test/unit/guitar.test.js': 17, 'test/unit/rate.test.js': 17, 'test/unit/parts.test.js': 15,
  'test/runtime/kick.test.js': 13,
};

const at = process.argv.indexOf('--part'), [part, of] = at < 0 ? [1, 1] : process.argv[at + 1].split('/').map(Number);
if (!(part >= 1 && part <= of)) throw new Error('--part 1/3: the first of three');
const files = globSync(['test/unit/*.test.js', 'test/runtime/*.test.js'], { cwd: ROOT }).map((f) => f.replaceAll('\\', '/'));
const takes = (f) => SECONDS[f] ?? 2, lists = Array.from({ length: of }, () => ({ files: [], s: 0 }));
for (const f of files.sort((a, b) => takes(b) - takes(a) || (a < b ? -1 : 1))) {
  const least = lists.reduce((m, l) => (l.s < m.s ? l : m));
  least.files.push(f); least.s += takes(f);
}
for (const f of Object.keys(SECONDS)) if (!files.includes(f)) throw new Error(`${f}: in test/node.js, but there is no such file`);

const mine = lists[part - 1].files, took = {};
let failed = false;
const tests = run({ files: mine.map((f) => join(ROOT, f)), concurrency: Number(process.env.RESONANT_TEST_CORES) || Math.max(2, availableParallelism() - 1) });
tests.on('test:fail', (e) => { if (e.todo === undefined) failed = true; });
for (const end of ['test:pass', 'test:fail']) tests.on(end, (e) => {
  if (e.nesting || !e.file) return;
  const f = relative(ROOT, e.file).replaceAll('\\', '/');
  took[f] = (took[f] ?? 0) + e.details.duration_ms / 1000;
});
tests.compose(new spec()).pipe(process.stdout);
process.on('exit', () => {
  const missing = mine.filter((f) => !(f in took));
  if (missing.length) { console.error(`no tests ran in ${missing.join(', ')}`); failed = true; }
  if (failed) process.exitCode = 1;
  const long = Object.entries(took).filter(([, s]) => s > 5).sort((a, b) => b[1] - a[1]);
  console.log(long.map(([f, s]) => `${s.toFixed(0).padStart(5)} s  ${f}`).join('\n'));
  if (!process.env.GITHUB_ACTIONS) return;
  const slow = long.filter(([f, s]) => s > 2 * takes(f) + 20).map(([f, s]) => `${f}: ${s.toFixed(0)} s, ${takes(f)} recorded`);
  for (const x of slow) console.log(`::warning title=Slower than it was::${x}`);
  if (process.env.GITHUB_STEP_SUMMARY) appendFileSync(process.env.GITHUB_STEP_SUMMARY, long.map(([f, s]) => `- ${f}: ${s.toFixed(0)} s, ${takes(f)} recorded\n`).join(''));
});
