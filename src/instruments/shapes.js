/**
 * Membrane outlines in unit coordinates: x, y in instrument radii, y pointing down.
 * The draw shader has matching signed-distance versions (src/app/draw.js) for the rim.
 */
export const SHAPES = {
  round: (x, y) => x * x + y * y < 1,
  square: (x, y) => Math.abs(x) < 0.886 && Math.abs(y) < 0.886, // same area as the unit circle
  star: (x, y) => {
    const r = Math.hypot(x, y), t = Math.atan2(-y, x) - Math.PI / 2;
    return r < 0.6 + 0.32 * Math.cos(5 * t);
  },
  heart: (x, y) => {
    const qx = Math.abs(x) * 0.62, qy = -y * 0.62 + 0.5;
    if (qx + qy > 1) return Math.hypot(qx - 0.25, qy - 0.75) < 0.35355;
    return qx < qy;
  },
};
export const SHAPE_NAMES = Object.keys(SHAPES);
