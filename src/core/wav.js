/** WAV files: the references are kept as (test/reference), and the WebAssembly's renders for the native tests (test/native/wasm_render.mjs); runtime/src/wav.cpp writes them byte for byte as here. */

/** A WAV file of float32 channels (format 3, IEEE float), or 16- or 24-bit PCM (bits; pcm16 is bits: 16). */
export function wavBytes(channels, rate, { pcm16 = false, bits = pcm16 ? 16 : 32 } = {}) {
  const C = channels.length, N = channels[0].length, bps = bits / 8, data = N * C * bps, float = bits === 32;
  const buf = new ArrayBuffer(44 + data), v = new DataView(buf);
  const str = (o, s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
  str(0, 'RIFF'); v.setUint32(4, 36 + data, true); str(8, 'WAVE');
  str(12, 'fmt '); v.setUint32(16, 16, true); v.setUint16(20, float ? 3 : 1, true); v.setUint16(22, C, true);
  v.setUint32(24, rate, true); v.setUint32(28, rate * C * bps, true); v.setUint16(32, C * bps, true); v.setUint16(34, bits, true);
  str(36, 'data'); v.setUint32(40, data, true);
  const full = 2 ** (bits - 1) - 1;
  let o = 44;
  for (let i = 0; i < N; i++) for (let c = 0; c < C; c++, o += bps) {
    const x = channels[c][i];
    if (float) { v.setFloat32(o, x, true); continue; }
    const q = Math.max(-full - 1, Math.min(full, Math.round(x * full)));
    if (bits === 16) v.setInt16(o, q, true); else { v.setUint8(o, q & 255); v.setUint8(o + 1, (q >> 8) & 255); v.setInt8(o + 2, q >> 16); }
  }
  return new Uint8Array(buf);
}

/** The channels of a WAV file that wavBytes writes (float32, 16- or 24-bit PCM) as Float32Arrays, and its rate. */
export function readWav(bytes) {
  const v = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const fmt = v.getUint16(20, true), C = v.getUint16(22, true), rate = v.getUint32(24, true), bits = v.getUint16(34, true);
  const bps = bits / 8, N = v.getUint32(40, true) / (C * bps), full = 2 ** (bits - 1) - 1;
  const ch = Array.from({ length: C }, () => new Float32Array(N));
  let o = 44;
  for (let i = 0; i < N; i++) for (let c = 0; c < C; c++, o += bps) {
    ch[c][i] = fmt === 3 ? v.getFloat32(o, true)
      : bits === 16 ? v.getInt16(o, true) / full
      : (v.getUint8(o) | (v.getUint8(o + 1) << 8) | (v.getInt8(o + 2) << 16)) / full;
  }
  return { channels: ch, rate };
}
