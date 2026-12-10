/**
 * Membrane outlines in unit coordinates, in the instrument language (src/lang/geometry.js): x, y in instrument
 * radii, y pointing down; each returns whether the place is inside. The draw shader has matching signed-distance
 * versions (src/app/draw.js) for the rim.
 */
export const SHAPES = {
  round: 'return x*x + y*y < 1.0;',
  square: 'return abs(x) < 0.886 && abs(y) < 0.886;',   // same area as the unit circle
  star: `
    let r = hypot(x, y);
    let t = atan2(-y, x) - 1.5707963267948966;   // pi/2
    return r < 0.6 + 0.32*cos(5.0*t);`,
  heart: `
    let qx = abs(x)*0.62;
    let qy = -y*0.62 + 0.5;
    var inside = qx < qy;
    if (qx + qy > 1.0) { inside = hypot(qx - 0.25, qy - 0.75) < 0.35355; }
    return inside;`,
};
export const SHAPE_NAMES = Object.keys(SHAPES);
