/**
 * The WebAssembly heap, shared by the engines in one instance. md_heap (src/modal/kernel.js) only knows where the
 * heap starts and grows memory; this hands out regions above it, one per owner (an engine, a grid core): an owner
 * asking again gets its own region back if it still fits, else a new one. So two engines in one instance never
 * overlap (md_heap alone gave every caller the same address). A region is given back for reuse when its owner is
 * garbage-collected (or at once, with heapFree), so making engines over and over doesn't grow memory for ever.
 * Regions start on 64 bytes (a cache line; the grid instruments' state is declared so aligned).
 */
const ALIGN = 64;
const arenas = new WeakMap();
const gone = new FinalizationRegistry(({ a, r }) => give(a, r));

/** A region of `bytes` for `owner` in `instance`'s heap: its byte address (0 if memory cannot grow). */
export function heapAlloc(instance, owner, bytes) {
  const x = instance.exports;
  let a = arenas.get(instance);
  if (!a) {
    const at = x.md_heap(0), base = (at + ALIGN - 1) & -ALIGN;   // md_heap's start, aligned
    a = { base, top: 0, owners: new WeakMap(), free: [] }; arenas.set(instance, a);
  }
  const had = a.owners.get(owner);
  if (had && had.bytes >= bytes) return a.base + had.off;
  if (had) heapFree(instance, owner);
  bytes = (bytes + ALIGN - 1) & -ALIGN;
  const i = a.free.findIndex((f) => f.bytes >= bytes);   // first fit among the regions given back
  let off;
  if (i >= 0) {
    const f = a.free[i]; off = f.off;
    if (f.bytes > bytes) { f.off += bytes; f.bytes -= bytes; } else a.free.splice(i, 1);
  } else {
    off = a.top;
    if (!x.md_heap(a.base - x.md_heap(0) + off + bytes)) return 0;   // grows memory to cover it
    a.top = off + bytes;
  }
  const r = { off, bytes };
  a.owners.set(owner, r);
  gone.register(owner, { a, r }, owner);
  return a.base + off;
}

/** Give back `owner`'s region in `instance` now, rather than when the owner is collected. */
export function heapFree(instance, owner) {
  const a = arenas.get(instance), r = a?.owners.get(owner);
  if (!r) return;
  a.owners.delete(owner); gone.unregister(owner);
  give(a, r);
}

function give(a, r) {
  a.free.push({ off: r.off, bytes: r.bytes });
  a.free.sort((p, q) => p.off - q.off);
  for (let i = 0; i + 1 < a.free.length;) {   // merge neighbours
    const p = a.free[i], q = a.free[i + 1];
    if (p.off + p.bytes === q.off) { p.bytes += q.bytes; a.free.splice(i + 1, 1); } else i++;
  }
}
