/**
 * Renders side by side (docs/development.md): node runs test files at the same time, but the tests in a file one after
 * another, and a render holds its thread. elsewhere(url, name, ...args) calls the function `name` of the module `url`
 * in a worker thread, as many at once as there are cores, and resolves with what it returns:
 *
 *   const [a, b] = await Promise.all([elsewhere(RUNS, 'run', x), elsewhere(RUNS, 'run', y)]);
 *
 * The module's tests must not be in it (each worker loads it), and args and result must be data.
 */
import { availableParallelism } from 'node:os';
import { fileURLToPath } from 'node:url';
import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads';

const MOST = Number(process.env.RESONANT_TEST_CORES) || availableParallelism();
const waiting = [], idle = [];
let workers = 0;

function hire() {
  const w = new Worker(fileURLToPath(import.meta.url), { workerData: 'elsewhere' });
  const gone = (error) => { if (!w.gone) { w.gone = true; workers--; w.job?.reject(error); next(); } };
  workers++;
  w.on('message', ({ value, error }) => {
    const { resolve, reject } = w.job;
    w.job = null;
    w.unref(); idle.push(w);   // (an idle worker doesn't keep the process)
    if (error) reject(error); else resolve(value);
    next();
  });
  w.on('error', gone);
  w.on('exit', (code) => gone(new Error(`a worker stopped (${code})`)));
  return w;
}

function next() {
  while (waiting.length && (idle.length || workers < MOST)) {
    const w = idle.pop() ?? hire();
    w.job = waiting.shift();
    w.ref();
    w.postMessage(w.job.call);
  }
}

export const elsewhere = (url, name, ...args) => new Promise((resolve, reject) => { waiting.push({ call: { url: String(url), name, args }, resolve, reject }); next(); });

if (!isMainThread && workerData === 'elsewhere') {
  parentPort.on('message', async ({ url, name, args }) => {
    try { parentPort.postMessage({ value: await (await import(url))[name](...args) }); } catch (error) { parentPort.postMessage({ error }); }
  });
}
