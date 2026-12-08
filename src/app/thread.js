/**
 * A Web Worker from bundled source. Some sandboxed frames refuse blob: workers, so a data: URL is tried next.
 * Returns null when neither is allowed, or when the page asked for none (#threads=0 or ?threads=0).
 */
let refused = /[#?&]threads=0/.test(location.href);
export function startThread(src) {
  if (refused || typeof Worker === 'undefined') return null;
  try { return new Worker(URL.createObjectURL(new Blob([src], { type: 'application/javascript' }))); } catch { /* try data: */ }
  try { return new Worker('data:application/javascript;charset=utf-8,' + encodeURIComponent(src)); } catch { refused = true; return null; }
}
/** Whether worker threads may still be started. */
export const threadsAllowed = () => !refused && typeof Worker !== 'undefined';
/** A worker failed to start after all (its script was refused): no more of them. */
export function refuseThreads() { refused = true; }
