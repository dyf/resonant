/**
 * The page needs to be cross-origin isolated (the mix's shared memory: docs/native.md, step 11). Served with the
 * headers (npm run serve), it is. Elsewhere this registers the service worker beside the page (coi-sw.js), which
 * adds them, and reloads once under it. Resolves true when isolated; false when it cannot be (opened from disk, no
 * service workers, or still not isolated after the reload); never, when it is reloading.
 */
const TRIED = 'resonant-coi-reload';

export async function isolate() {
  if (globalThis.crossOriginIsolated) { sessionStorage.removeItem(TRIED); return true; }
  if (!window.isSecureContext || !navigator.serviceWorker) return false;
  if (navigator.serviceWorker.controller && sessionStorage.getItem(TRIED)) return false;   // reloaded under it, still not
  try {
    const reg = await navigator.serviceWorker.register(new URL('coi-sw.js', location.href));
    const sw = reg.installing ?? reg.waiting ?? reg.active;
    if (sw && sw.state !== 'activated') await new Promise((ok) => sw.addEventListener('statechange', () => sw.state === 'activated' && ok()));
  } catch (e) {
    console.warn('no service worker for cross-origin isolation:', e);
    return false;
  }
  sessionStorage.setItem(TRIED, '1');
  location.reload();
  return new Promise(() => {});
}

/** What the page says when it cannot be isolated. */
export const NOT_ISOLATED = 'This page needs shared memory for its sound, which a browser gives only to a page served '
  + 'with two headers (Cross-Origin-Opener-Policy: same-origin, Cross-Origin-Embedder-Policy: require-corp). Serve it '
  + 'with npm run serve, or from a web server (http or https) with coi-sw.js beside it, which adds them. '
  + 'Opened from disk, it cannot play.';
