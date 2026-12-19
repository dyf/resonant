/* Made by test/reference/grid_tune.js: for each grid size, the factor on the stiffness per step (mu) that puts
   the plate's lowest 16 tones where the tuned grid (ref) has them (the median of their ratios). */
export const GRID_TUNE = {
  hihat: { ref: 88, mu: { 24: 1.1889, 28: 1.1997, 32: 1.2022, 36: 1.1551, 40: 1.1341, 44: 1.1442, 48: 1.0976, 52: 1.059, 56: 1.064, 60: 1.0235, 64: 1.0122, 72: 1.012, 80: 1.0217, 88: 1 } },
  cymbal: { ref: 64, mu: { 20: 1.0854, 24: 1.0968, 28: 1.0572, 32: 1.0558, 36: 1.0235, 40: 1.0364, 44: 1.0337, 48: 1.0292, 52: 1.0162, 56: 1.0113, 60: 1.0072, 64: 1 } },
};
