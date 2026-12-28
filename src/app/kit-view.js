/**
 * The whole kit on one canvas, as the drummer sees it from the throne: the cymbals and toms at the back, the hi-hat,
 * snare, kick and floor tom in front, the bass and guitar below them and the piano along the bottom. Each piece is a tile:
 * a disc for a drum or cymbal (its picture, drawn by the renderer at the tile's centre and radius), a strip for a string
 * instrument or the piano's keys.
 *
 * Places are in a box 1.6 wide and 1.26 high, fitted into the view: [x, y, radius] of what is drawn (a hi-hat: each
 * of its two cymbals), and [x, y, w, h] of a strip or the keys.
 */
export const DISCS = {
  crash: [0.22, 0.2, 0.16], tom1: [0.6, 0.16, 0.095], tom2: [0.86, 0.16, 0.11], ride: [1.31, 0.21, 0.175],
  hihat: [0.3, 0.53, 0.115], snare: [0.63, 0.52, 0.11], kick: [0.95, 0.52, 0.16], floor: [1.31, 0.56, 0.14],
};
export const STRIPS = { bass: [0.04, 0.83, 0.74, 0.17], guitar: [0.82, 0.83, 0.74, 0.17] };
export const KEYS = { piano: [0.04, 1.07, 1.52, 0.155] };
const HIGH = 1.26;
/** The pieces the kit view shows, in drawing order. */
export const KIT_PIECES = [...Object.keys(DISCS), ...Object.keys(STRIPS), ...Object.keys(KEYS)];

/**
 * The tiles for a view W by H (CSS px): { piece, kind: 'disc', cx, cy (what shows), pcx (the picture's centre:
 * cx but for the hi-hat), r (the instrument's radius, as the renderer draws it), hx, hy (half the footprint),
 * clip (the part of the picture to draw, or none) } or { piece, kind: 'strip' or 'keys', rect: { x, y, w, h, fill } }.
 * draw: a piece's spec.draw (the hi-hat's two discs: xc, rd in instrument radii), or undefined.
 */
export function kitTiles(W, H, drawOf = () => undefined) {
  const s = Math.min(W / 1.6, H / HIGH), ox = (W - 1.6 * s) / 2, oy = (H - HIGH * s) / 2;
  const tiles = [];
  for (const [piece, [x, y, rad]] of Object.entries(DISCS)) {
    const d = drawOf(piece), cx = ox + x * s, cy = oy + y * s;
    if (d) {
      // the hi-hat's two cymbals, drawn side by side (the top one left): from the throne only the top one shows,
      // so the tile is it alone. The picture's centre is the grid's, xc to the right of it; clip: the top disc
      const r = (rad * s) / d.rd, e = rad * s + 4;
      tiles.push({ piece, kind: 'disc', cx, cy, pcx: cx + d.xc * r, r, hx: rad * s, hy: rad * s, clip: { x: cx - e, y: cy - e, w: 2 * e, h: 2 * e } });
    } else tiles.push({ piece, kind: 'disc', cx, cy, pcx: cx, r: rad * s, hx: rad * s, hy: rad * s });
  }
  for (const [kind, all] of [['strip', STRIPS], ['keys', KEYS]]) {
    for (const [piece, [x, y, w, h]] of Object.entries(all)) tiles.push({ piece, kind, rect: { x: ox + x * s, y: oy + y * s, w: w * s, h: h * s, fill: 0.62 } });
  }
  return tiles;
}

/** The tile under (px, py), or null. */
export function tileAt(tiles, px, py) {
  for (const t of tiles) {
    if (t.kind === 'disc' && Math.abs(px - t.cx) <= t.hx * 1.04 && Math.abs(py - t.cy) <= t.hy * 1.04) return t;
    if (t.rect && px >= t.rect.x && px <= t.rect.x + t.rect.w && py >= t.rect.y && py <= t.rect.y + t.rect.h) return t;
  }
  return null;
}
