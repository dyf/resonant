import { LOW, STRINGS, keyRects } from './keyboard.js';
/**
 * WebGL2 renderer for the vibrating surfaces, plus a 2-D overlay for the mic, the finger and labels. Each piece's
 * picture (a Picture: its grid's mask and its surface) has textures of its own, so one canvas can draw one piece
 * large or the whole kit side by side. The surface texture holds displacement (r) and recent peak amplitude (b)
 * per cell.
 */
const VS = `#version 300 es
out vec2 v;
void main() { vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2); v = p; gl_Position = vec4(p * 2. - 1., 0., 1.); }`;

// Distances are measured in RIM units: 1/44 of the instrument radius, so the rim looks the same at any grid size.
const FS = `#version 300 es
precision highp float; precision highp int;
uniform sampler2D S, Mk;
uniform int N, shp, look;
uniform float mode, gv, AR, XC, RDK;   // XC, RDK: hi-hat (look 2) disc centre offset and radius, in units of AR
in vec2 v; out vec4 o;
const float RIM = 44.;
float H(vec2 p) {            // implicit outline (negative inside), matching runtime/src/drum_spec.cpp, in the order of src/instruments/shapes.js
  if (shp == 0) return length(p) - 1.;
  if (shp == 1) { vec2 d = abs(p) - .886; return max(d.x, d.y); }
  if (shp == 2) { float t = atan(-p.y, p.x) - 1.5708; return length(p) - (.6 + .32 * cos(5. * t)); }
  vec2 q = vec2(abs(p.x), -p.y) * .62 + vec2(0., .5);
  if (q.x + q.y > 1.) return (length(q - vec2(.25, .75)) - .35355) / .62;
  vec2 a = q - vec2(0., 1.), b = q - .5 * max(q.x + q.y, 0.);
  return sqrt(min(dot(a, a), dot(b, b))) * sign(q.x - q.y) / .62;
}
float SD(vec2 g) {           // approximate signed distance to the outline, in RIM units
  vec2 p = (g - float(N) * .5) / AR, e = vec2(.003, 0.);
  vec2 gr = vec2(H(p + e.xy) - H(p - e.xy), H(p + e.yx) - H(p - e.yx)) / .006;
  return H(p) / max(length(gr), 1e-3) * RIM;
}
vec4 bl(sampler2D t, vec2 g) {  // bilinear fetch
  g -= .5; ivec2 i = clamp(ivec2(floor(g)), ivec2(0), ivec2(N - 2)); vec2 f = clamp(g - vec2(i), 0., 1.);
  return mix(mix(texelFetch(t, i, 0), texelFetch(t, i + ivec2(1, 0), 0), f.x), mix(texelFetch(t, i + ivec2(0, 1), 0), texelFetch(t, i + ivec2(1, 1), 0), f.x), f.y);
}
void main() {
  vec2 g = vec2(v.x, 1. - v.y) * float(N);
  vec4 mk = bl(Mk, g);
  float dd = mk.b * 8. > 4. ? -1. : SD(g) + .8;
  float ar = AR; vec2 cen = vec2(float(N) * .5);
  if (look == 2) {                       // hi-hat: two cymbals side by side, drawn like the cymbal
    cen.x += (g.x < float(N) * .5 ? -XC : XC) * AR; ar = RDK * AR; dd = -1.;
  }
  if (look >= 1) {
    float rr = length(g - cen) / ar;
    if (rr > 1.) { float e = (rr - 1.) * RIM; if (e < 1.4) { o = vec4(.25, .16, .05, 1. - e / 1.4); } else discard; return; }
    if (rr < .1) { o = vec4(.15, .1, .05, 1.); return; }
  }
  if (look == 2 && mk.r < .5) { o = vec4(vec3(.8, .6, .27) * .86, 1.); return; }   // hi-hat: rim cells the grid leaves out
  if (dd > 0. || mk.r < .5) {          // brass hoop, then the red shell
    dd = max(dd, 0.);
    vec2 p = (g - float(N) * .5) / AR * RIM;
    if (dd < 2.8) { o = vec4(mix(vec3(.98, .84, .5), vec3(.42, .27, .07), dd / 2.8) * (.85 + .3 * sin(p.x * .15 + p.y * .1)), 1.); }
    else if (dd < 6.) { o = vec4(vec3(.56, .14, .08) * (1.1 - (dd - 2.8) / 8.), smoothstep(6., 5.3, dd)); }
    else discard;
    return;
  }
  vec4 s = bl(S, g);
  vec3 skin = vec3(.95, .9, .8), col;
  if (look >= 1) {
    vec2 q = (g - cen) / ar; float rr = length(q), an = atan(q.y, q.x);
    skin = vec3(.8, .6, .27) * (.9 + .07 * sin(rr * RIM * 5.) + .12 * cos(2. * an - .6)) * (rr < .3 ? 1.08 : 1.);
  }
  if (mode < .5) {                     // vibration: log-scaled recent peak amplitude
    float e = clamp(log(1. + s.b * gv) / log(1. + gv), 0., 1.);
    vec3 hot = look >= 1 ? vec3(.95, .45, .15) : vec3(.83, .24, .1);
    col = mix(skin * .93, hot, smoothstep(0., .55, e));
    col = mix(col, vec3(1., .9, .6), smoothstep(.55, 1., e));
  } else {                             // snapshot: shaded displacement
    vec4 sx = bl(S, g + vec2(1., 0.)), sy = bl(S, g + vec2(0., 1.));
    float h = s.r * gv, L = .92 + ((sx.r - s.r) * .6 + (sy.r - s.r) * .8) * gv * 5.;
    col = skin * clamp(L, .3, 1.3) + vec3(h, 0., -h) * .35;
  }
  o = vec4(col, 1.);
}`;

const SCREEN_RADIUS = 0.4231; // instrument radius as a fraction of the drawing square
const FRET_MARKS = [3, 5, 7, 9, 12, 15, 17, 19, 21];

export class Renderer {
  constructor(glCanvas, overlayCanvas, onError) {
    this.glc = glCanvas; this.ov = overlayCanvas; this.octx = overlayCanvas.getContext('2d');
    const gl = (this.gl = glCanvas.getContext('webgl2', { antialias: false, premultipliedAlpha: false, alpha: true }));
    if (!gl) { onError('This needs WebGL2 for drawing, which this browser does not offer.'); throw new Error('no webgl2'); }
    this.prog = this.compile(onError);
    gl.bindVertexArray(gl.createVertexArray());
    this.cur = null;   // the picture draw() shows (setGrid, setSurface)
    this.view = { W: 1, H: 1, D: 1, dpr: 1 };
    try {
      const ext = gl.getExtension('WEBGL_debug_renderer_info');
      this.rendererName = ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
    } catch { this.rendererName = 'unknown'; }
  }

  compile(onError) {
    const gl = this.gl, p = gl.createProgram();
    for (const [type, src] of [[gl.VERTEX_SHADER, VS], [gl.FRAGMENT_SHADER, FS]]) {
      const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) { onError('Shader error: ' + gl.getShaderInfoLog(s)); throw new Error('shader'); }
      gl.attachShader(p, s);
    }
    gl.linkProgram(p);
    const U = {};
    for (let i = 0, n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); i < n; i++) { const nm = gl.getActiveUniform(p, i).name; U[nm] = gl.getUniformLocation(p, nm); }
    return { p, U };
  }

  resize(W, H) {
    const dpr = Math.min(devicePixelRatio || 1, 2);
    this.view = { W, H, D: Math.min(W, H) * 0.94, dpr };
    for (const c of [this.glc, this.ov]) { c.width = Math.round(W * dpr); c.height = Math.round(H * dpr); }
    this.octx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  /** Instrument radius on screen, in CSS pixels. */
  radiusPx() { return this.view.D * SCREEN_RADIUS; }
  /** Convert a pointer position (CSS px relative to the figure) to unit coordinates. */
  toUnit(px, py) { const r = this.radiusPx(); return [(px - this.view.W / 2) / r, (py - this.view.H / 2) / r]; }

  tex(t, w, h, internal, format, type, data) {
    const gl = this.gl;
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texImage2D(gl.TEXTURE_2D, 0, internal, w, h, 0, format, type, data);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  }
  /** A picture for a grid: its mask and a still surface, in textures of its own (drop() it when done). */
  picture(grid) {
    const gl = this.gl, p = { grid, vis: new Float32Array(grid.NN * 4), visTex: gl.createTexture(), maskTex: gl.createTexture() };
    this.tex(p.maskTex, grid.G, grid.G, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, grid.tex);
    this.surface(p, null);
    return p;
  }
  /** A picture's new surface ({ u, e } per cell), or null: still. */
  surface(p, s) {
    const gl = this.gl, NN = p.grid.NN, V = p.vis;
    if (s) for (let i = 0; i < NN; i++) { V[i * 4] = s.u[i]; V[i * 4 + 2] = s.e[i]; } else V.fill(0);
    this.tex(p.visTex, p.grid.G, p.grid.G, gl.RGBA32F, gl.RGBA, gl.FLOAT, V);
  }
  drop(p) { if (p) { this.gl.deleteTexture(p.visTex); this.gl.deleteTexture(p.maskTex); } }
  /** The grid draw() shows (null: none, a string instrument). */
  setGrid(grid) { this.drop(this.cur); this.cur = grid ? this.picture(grid) : null; }
  get grid() { return this.cur?.grid ?? null; }
  setSurface(s) { if (this.cur) this.surface(this.cur, s); }
  /** Both layers cleared, for a frame. */
  clear() {
    const gl = this.gl;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, this.glc.width, this.glc.height); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT);
    this.octx.clearRect(0, 0, this.view.W, this.view.H);
  }

  /**
   * A string instrument, as a player reads tablature: the neck to the left (nut, frets), the body to the right
   * (pickups, the bridge), the highest string on top. strings: [{ fret, y: displacement along the string from its
   * fret to the bridge (m) }]; look: { n strings, names, scale, frets, pickups (m from the bridge) }. rect: where
   * (CSS px; the whole view by default), and fill: the share of its height the strings span.
   */
  stringGeometry(n, rect = this.whole()) {
    const { x, y, w: W, h: H, fill = 0.36 } = rect, x0 = x + W * 0.06, x1 = x + W * 0.96, gap = Math.min((H * fill) / n, 34), top = y + H * 0.5 - (gap * (n - 1)) / 2;
    return { x0, x1, top, gap, n, xAt: (d, scale) => x1 - (d / scale) * (x1 - x0), yOf: (s) => top + (n - 1 - s) * gap };
  }
  whole() { return { x: 0, y: 0, w: this.view.W, h: this.view.H }; }
  drawStrings(strings, { n, names, scale, frets: FRETS, pickups, held }, rect) {
    const c = this.octx, g = this.stringGeometry(n, rect), { x0, x1, gap } = g;
    const yT = g.yOf(n - 1) - gap * 0.7, yB = g.yOf(0) + gap * 0.7, fx = (f) => g.xAt(scale * 2 ** (-f / 12), scale);
    // the body, the neck, fret markers, frets, the nut
    c.fillStyle = '#5a1f12'; c.beginPath(); c.roundRect(fx(FRETS) - 30, yT - gap * 1.2, x1 - fx(FRETS) + 50, yB - yT + gap * 2.4, 40); c.fill();
    c.fillStyle = '#2b1a10'; c.fillRect(x0, yT, fx(FRETS) - x0 + 6, yB - yT);
    c.fillStyle = 'rgba(240,225,200,.55)';
    for (const f of FRET_MARKS.filter((f) => f <= FRETS)) {
      const x = (fx(f - 1) + fx(f)) / 2, ys = f === 12 ? [yT + (yB - yT) * 0.3, yT + (yB - yT) * 0.7] : [(yT + yB) / 2];
      for (const y of ys) { c.beginPath(); c.arc(x, y, 4, 0, 7); c.fill(); }
    }
    c.strokeStyle = '#c9c4bb'; c.lineWidth = 2;
    for (let f = 1; f <= FRETS; f++) { const x = fx(f); c.beginPath(); c.moveTo(x, yT); c.lineTo(x, yB); c.stroke(); }
    c.fillStyle = '#efe6d2'; c.fillRect(x0 - 4, yT, 6, yB - yT);
    // pickups and the bridge
    c.fillStyle = '#111';
    for (const d of pickups) { const x = g.xAt(d, scale); c.beginPath(); c.roundRect(x - 9, yT - 4, 18, yB - yT + 8, 4); c.fill(); }
    c.fillStyle = '#9a958c'; c.fillRect(x1 - 4, yT - 6, 10, yB - yT + 12);
    // the strings: straight from the nut to the fret, moving from there to the bridge (1 mm drawn as 10 px)
    for (let s = 0; s < n; s++) {
      const st = strings?.[s], fret = st?.fret ?? held?.[s] ?? 0, y0 = g.yOf(s), xf = fret ? fx(fret) : x0, ys = st?.y;
      let amp = 0;
      c.strokeStyle = '#d8d2c4'; c.lineWidth = Math.max(1, 3.2 - (2.2 * s) / Math.max(1, n - 1));
      c.beginPath(); c.moveTo(x0, y0); c.lineTo(xf, y0); c.stroke();
      c.beginPath(); c.moveTo(xf, y0);
      if (ys) {
        // the shape runs from the fret (index 0... at x = L (p + .5)/P from the bridge): draw it from the fret to the bridge
        const P = ys.length;
        for (let p = P - 1; p >= 0; p--) {
          const d = ((p + 0.5) / P) * scale * 2 ** (-fret / 12), v = Math.max(-1, Math.min(1, ys[p] * 1e4 / gap)) * gap * 0.45;
          amp = Math.max(amp, Math.abs(v));
          c.lineTo(g.xAt(d, scale), y0 - v);
        }
      }
      c.lineTo(x1, y0);
      const hot = Math.min(1, amp / (gap * 0.25));
      c.strokeStyle = `rgb(${216 + 39 * hot},${210 - 120 * hot},${196 - 170 * hot})`; c.stroke();
      if (fret) { c.fillStyle = 'rgba(200,55,30,.85)'; c.beginPath(); c.arc((fx(fret - 1) + fx(fret)) / 2, y0, 7, 0, 7); c.fill(); }
    }
    c.fillStyle = '#fbf8f3'; c.font = '12px system-ui'; c.textAlign = 'right';
    names.forEach((nm, s) => c.fillText(nm, x0 - 10, g.yOf(s) + 4));
  }
  /**
   * The piano's keyboard (keyboard.js) in rect, its strings above the keys. state: each key's { u: 1 while it is down, e: how
   * hard its strings pull on the bridge (N) }, or none.
   */
  drawKeys(state, rect) {
    const c = this.octx, { x, y, w, h } = rect, top = y + h * STRINGS;
    c.fillStyle = '#15110f'; c.beginPath(); c.roundRect(x - 8, y - 6, w + 16, h + 12, 6); c.fill();
    c.fillStyle = '#3a2413'; c.fillRect(x, y, w, top - y - 3);
    for (const k of keyRects(rect)) {
      const down = state?.u[k.pitch - LOW] > 0.5, pull = state?.e[k.pitch - LOW] ?? 0;
      // its strings: brighter by the decibel, from 0.01 N to 30
      const hot = Math.max(0, Math.min(1, (Math.log10(pull + 1e-9) + 2) / 3.5)), mid = k.x + k.w / 2;
      c.strokeStyle = `rgb(${120 + 135 * hot},${100 + 60 * hot},${78 - 40 * hot})`; c.lineWidth = Math.max(1, w / 700) * (1 + 1.6 * hot);
      c.beginPath(); c.moveTo(mid, y + 2); c.lineTo(mid, top - 4); c.stroke();
      c.fillStyle = down ? '#d9793a' : k.black ? '#1d1816' : '#f4efe4';
      c.beginPath(); c.roundRect(k.x + 0.5, k.y, k.w - 1, k.h, [0, 0, 2, 2]); c.fill();
    }
    c.fillStyle = '#8c1f16'; c.fillRect(x, top - 3, w, 3);   // the felt behind the keys
  }

  /** Where a pointer is on the strings: { s, fret } (fret 0 past the frets: the open string, plucked over the body). */
  stringAt(px, py, { n, scale, frets: FRETS }, rect) {
    const g = this.stringGeometry(n, rect), s = Math.round(n - 1 - (py - g.top) / g.gap);
    if (s < 0 || s > n - 1 || Math.abs(py - g.yOf(s)) > g.gap * 0.6) return null;
    const fx = (f) => g.xAt(scale * 2 ** (-f / 12), scale);
    if (px < g.x0 - 10) return null;
    for (let f = 1; f <= FRETS; f++) if (px < fx(f)) return { s, fret: f };
    return { s, fret: 0 };
  }

  /** The picture on show, filling the view. opts: as drawPicture's. */
  draw(opts) {
    this.clear();
    if (this.cur) this.drawPicture(this.cur, this.view.W / 2, this.view.H / 2, this.radiusPx(), opts);
  }
  /**
   * A picture with its centre at (cx, cy) and the instrument's radius r (CSS px). opts: { look, shape (index),
   * snapshot, draw (spec.draw), mic: [ux,uy] or null, finger: [ux,uy] or null, fingerRadius, clip: { x, y, w, h }
   * (CSS px: draw only there) or none }.
   */
  drawPicture(p, cx, cy, r, opts) {
    const gl = this.gl, { H, dpr } = this.view, g = p.grid, U = this.prog.U;
    const side = (r * g.G) / g.R, x0 = cx - side / 2, y0 = cy - side / 2;
    gl.viewport(Math.round(x0 * dpr), Math.round((H - y0 - side) * dpr), Math.round(side * dpr), Math.round(side * dpr));
    gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.useProgram(this.prog.p);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, p.visTex); gl.uniform1i(U.S, 0);
    gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, p.maskTex); gl.uniform1i(U.Mk, 1);
    gl.uniform1i(U.N, g.G); gl.uniform1i(U.look, opts.look); gl.uniform1i(U.shp, opts.shape);
    gl.uniform1f(U.AR, g.R); gl.uniform1f(U.XC, opts.draw?.xc ?? 0); gl.uniform1f(U.RDK, opts.draw?.rd ?? 1); gl.uniform1f(U.mode, opts.snapshot ? 1 : 0); gl.uniform1f(U.gv, opts.snapshot ? 3 : 30);
    const k = opts.clip;
    if (k) { gl.enable(gl.SCISSOR_TEST); gl.scissor(Math.round(k.x * dpr), Math.round((H - k.y - k.h) * dpr), Math.round(k.w * dpr), Math.round(k.h * dpr)); }
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    if (k) gl.disable(gl.SCISSOR_TEST);

    const c = this.octx;
    if (opts.mic) {
      const [mx, my] = [cx + opts.mic[0] * r, cy + opts.mic[1] * r];
      c.fillStyle = '#1b1513'; c.strokeStyle = '#fbf8f3'; c.lineWidth = 2;
      c.beginPath(); c.arc(mx, my, 7, 0, 7); c.fill(); c.stroke();
      c.fillStyle = '#fbf8f3'; c.fillRect(mx - 1.5, my - 3, 3, 6);
    }
    if (opts.finger) {
      c.fillStyle = 'rgba(200,55,30,.25)'; c.strokeStyle = 'rgba(200,55,30,.8)';
      c.beginPath(); c.arc(cx + opts.finger[0] * r, cy + opts.finger[1] * r, opts.fingerRadius * r, 0, 7); c.fill(); c.stroke();
    }
  }

  /** A line of text on the overlay, centred on (x, y). */
  /** Text centred on (x, y), underlined if asked; returns its box { x, y, w, h } (CSS px). */
  label(text, x, y, { size = 13, color = '#f2ebe2', alpha = 1, weight = 600, underline = false } = {}) {
    const c = this.octx;
    c.globalAlpha = alpha; c.fillStyle = color; c.font = `${weight} ${size}px "Instrument Sans", system-ui, sans-serif`;
    c.textAlign = 'center'; c.textBaseline = 'middle'; c.fillText(text, x, y);
    const w = c.measureText(text).width;
    if (underline) c.fillRect(x - w / 2, y + size * 0.6, w, 1);
    c.globalAlpha = 1; c.textBaseline = 'alphabetic';
    return { x: x - w / 2, y: y - size * 0.7, w, h: size * 1.4 };
  }
  /** An outline: a circle (r) or, with h, a rounded box w by h, centred on (x, y). */
  ring(x, y, r, { h, color = '#c9973a', width = 2, dash = null } = {}) {
    const c = this.octx;
    c.strokeStyle = color; c.lineWidth = width; c.setLineDash(dash ?? []);
    c.beginPath();
    if (h == null) c.arc(x, y, r, 0, 7); else c.roundRect(x - r / 2, y - h / 2, r, h, 12);
    c.stroke(); c.setLineDash([]);
  }
}