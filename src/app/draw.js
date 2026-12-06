/**
 * WebGL2 renderer for the vibrating surface, plus a 2-D overlay for the mic and finger.
 * The surface texture holds displacement (r) and recent peak amplitude (b) per cell.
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
float H(vec2 p) {            // implicit outline (negative inside), matching src/instruments/shapes.js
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

export class Renderer {
  constructor(glCanvas, overlayCanvas, onError) {
    this.glc = glCanvas; this.ov = overlayCanvas; this.octx = overlayCanvas.getContext('2d');
    const gl = (this.gl = glCanvas.getContext('webgl2', { antialias: false, premultipliedAlpha: false, alpha: true }));
    if (!gl) { onError('This needs WebGL2 for drawing, which this browser does not offer.'); throw new Error('no webgl2'); }
    this.prog = this.compile(onError);
    gl.bindVertexArray(gl.createVertexArray());
    this.visTex = gl.createTexture(); this.maskTex = gl.createTexture();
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
  setGrid(grid) {
    this.grid = grid;
    this.vis = new Float32Array(grid.NN * 4);
    const gl = this.gl;
    this.tex(this.maskTex, grid.G, grid.G, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, grid.tex);
    this.setSurface(null);
  }
  setSurface(s) {
    const gl = this.gl, NN = this.grid.NN, V = this.vis;
    if (s) for (let i = 0; i < NN; i++) { V[i * 4] = s.u[i]; V[i * 4 + 2] = s.e[i]; } else V.fill(0);
    this.tex(this.visTex, this.grid.G, this.grid.G, gl.RGBA32F, gl.RGBA, gl.FLOAT, V);
  }

  /** opts: { look, shape (index), snapshot, mic: [ux,uy], finger: [ux,uy]|null, fingerRadius } */
  draw(opts) {
    const gl = this.gl, { W, H, dpr } = this.view, g = this.grid, U = this.prog.U;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, this.glc.width, this.glc.height); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT);
    this.octx.clearRect(0, 0, W, H);
    if (!g) return;
    const r = this.radiusPx(), side = (r * g.G) / g.R, x0 = (W - side) / 2, y0 = (H - side) / 2;
    gl.viewport(Math.round(x0 * dpr), Math.round((H - y0 - side) * dpr), Math.round(side * dpr), Math.round(side * dpr));
    gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.useProgram(this.prog.p);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, this.visTex); gl.uniform1i(U.S, 0);
    gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, this.maskTex); gl.uniform1i(U.Mk, 1);
    gl.uniform1i(U.N, g.G); gl.uniform1i(U.look, opts.look); gl.uniform1i(U.shp, opts.shape);
    gl.uniform1f(U.AR, g.R); gl.uniform1f(U.XC, opts.draw?.xc ?? 0); gl.uniform1f(U.RDK, opts.draw?.rd ?? 1); gl.uniform1f(U.mode, opts.snapshot ? 1 : 0); gl.uniform1f(U.gv, opts.snapshot ? 3 : 30);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    const c = this.octx, cx = W / 2, cy = H / 2;
    const [mx, my] = [cx + opts.mic[0] * r, cy + opts.mic[1] * r];
    c.fillStyle = '#1b1513'; c.strokeStyle = '#fbf8f3'; c.lineWidth = 2;
    c.beginPath(); c.arc(mx, my, 7, 0, 7); c.fill(); c.stroke();
    c.fillStyle = '#fbf8f3'; c.fillRect(mx - 1.5, my - 3, 3, 6);
    if (opts.finger) {
      c.fillStyle = 'rgba(200,55,30,.25)'; c.strokeStyle = 'rgba(200,55,30,.8)';
      c.beginPath(); c.arc(cx + opts.finger[0] * r, cy + opts.finger[1] * r, opts.fingerRadius * r, 0, 7); c.fill(); c.stroke();
    }
  }
}
