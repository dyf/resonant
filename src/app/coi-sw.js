/**
 * A service worker that makes the page cross-origin isolated on a host that cannot send the headers itself (a
 * static host): every response it passes on gets Cross-Origin-Opener-Policy: same-origin and
 * Cross-Origin-Embedder-Policy: require-corp, which the mix's shared memory needs (docs/native.md, step 11). The
 * page registers it (src/app/isolate.js) and reloads once, controlled by it. Built as dist/coi-sw.js, beside the page.
 */
self.addEventListener('install', () => self.skipWaiting());
self.addEventListener('activate', (e) => e.waitUntil(self.clients.claim()));
self.addEventListener('fetch', (e) => {
  const r = e.request;
  if (r.cache === 'only-if-cached' && r.mode !== 'same-origin') return;   // (a Chrome quirk: such a fetch throws)
  e.respondWith(fetch(r).then((res) => {
    if (res.status === 0) return res;   // opaque: as it is
    const h = new Headers(res.headers);
    h.set('Cross-Origin-Opener-Policy', 'same-origin');
    h.set('Cross-Origin-Embedder-Policy', 'require-corp');
    return new Response(res.body, { status: res.status, statusText: res.statusText, headers: h });
  }));
});
