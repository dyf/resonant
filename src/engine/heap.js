/**
 * The WebAssembly heap, shared by the engines in one instance. md_heap (src/modal/kernel.js) only knows where the
 * heap starts and grows memory; this hands out regions above it, one per owner (an engine): an owner asking again
 * gets its own region back if it still fits, else a new one above everything given out. So two engines in one
 * instance never overlap (md_heap alone gave every caller the same address).
 */
const arenas = new WeakMap();

/** A region of `bytes` for `owner` in `instance`'s heap: its byte address (0 if memory cannot grow). */
export function heapAlloc(instance, owner, bytes) {
  const x = instance.exports;
  let a = arenas.get(instance);
  if (!a) { a = { base: x.md_heap(0), top: 0, owners: new Map() }; arenas.set(instance, a); }
  const had = a.owners.get(owner);
  if (had && had.bytes >= bytes) return a.base + had.off;
  const off = (a.top + 15) & ~15;
  if (!x.md_heap(off + bytes)) return 0;             // grows memory to cover it
  a.top = off + bytes;
  a.owners.set(owner, { off, bytes });
  return a.base + off;
}
