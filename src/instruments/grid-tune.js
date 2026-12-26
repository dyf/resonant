/* Made by test/reference/grid_tune.js: for each grid size, the factor on the stiffness per step (mu) that puts
   the plate's lowest 16 tones where the tuned grid (ref) has them (the median of their ratios). */
export const GRID_TUNE = {
  hihat: { ref: 128, mu: { 72: 1.1133, 80: 1.0964, 88: 1.0815, 96: 1.0638, 104: 1.0439, 112: 1.0373, 120: 1.0266, 128: 1 } },
  cymbal: { ref: 64, mu: { 36: 1.1133, 40: 1.0964, 44: 1.0815, 48: 1.0638, 52: 1.0439, 56: 1.0373, 60: 1.0266, 64: 1 } },
};
