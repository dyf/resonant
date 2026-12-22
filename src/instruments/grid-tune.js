/* Made by test/reference/grid_tune.js: for each grid size, the factor on the stiffness per step (mu) that puts
   the plate's lowest 16 tones where the tuned grid (ref) has them (the median of their ratios). */
export const GRID_TUNE = {
  hihat: { ref: 88, mu: { 24: 1.3019, 28: 1.2049, 32: 1.1376, 36: 1.0774, 40: 1.0025, 42: 0.978, 44: 1.0028, 48: 0.9914, 52: 0.9935, 56: 0.9782, 60: 0.9866, 64: 1.0405, 72: 1.0292, 80: 1.0232, 88: 1 } },
  cymbal: { ref: 64, mu: { 20: 1.0854, 24: 1.0968, 28: 1.0572, 32: 1.0558, 36: 1.0235, 40: 1.0364, 44: 1.0337, 48: 1.0292, 52: 1.0162, 56: 1.0113, 60: 1.0072, 64: 1 } },
};
