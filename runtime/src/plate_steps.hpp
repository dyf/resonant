// How long a step a cymbal's bending takes, and its correction's weights: what its spec (plate_spec.hpp) and its step (plate_step.hpp;
// on the GPU plate.wgsl) go by.
#pragma once

namespace resonant {

/** The stiffness a step, mu, that the plain bending is stable at, at most: mu^2 times its largest eigenvalue, 64, stays under 4. A longer
 * step takes the corrected one (plate_step.hpp, Corrected). */
inline constexpr double PLAIN_MOST = 0.2375;
/** The longest step the corrected one is for: a 96 x 96 hi-hat's or a 52 x 52 crash's, at one step a 48 kHz sample. */
inline constexpr double CORRECTED_MOST = 0.65;

/** The correction's weights, e, then d, by mu sqrt(D) = 0, WEIGHT_STEP.. (test/reference/bending_weights.py). */
inline constexpr float WEIGHT_STEP = 0.025f;
inline constexpr float WEIGHTS[2][33] = {
    {0.1251f, 0.1252f, 0.1256f, 0.1262f, 0.1268f, 0.1279f, 0.1300f, 0.1369f, 0.1403f, 0.1371f, 0.1311f,
     0.1155f, 0.0920f, 0.0692f, 0.0478f, 0.0308f, 0.0139f, -0.0007f, -0.0152f, -0.0274f, -0.0379f, -0.0479f,
     -0.0566f, -0.0646f, -0.0723f, -0.0794f, -0.0861f, -0.0923f, -0.0972f, -0.1007f, -0.1048f, -0.1096f, -0.1182f},
    {-0.0128f, -0.0133f, -0.0154f, -0.0186f, -0.0230f, -0.0288f, -0.0366f, -0.0506f, -0.0623f, -0.0687f, -0.0745f,
     -0.0753f, -0.0694f, -0.0622f, -0.0547f, -0.0496f, -0.0432f, -0.0379f, -0.0317f, -0.0269f, -0.0231f, -0.0191f,
     -0.0159f, -0.0129f, -0.0098f, -0.0069f, -0.0041f, -0.0015f, 0.0000f, 0.0000f, 0.0006f, 0.0017f, 0.0062f},
};

}  // namespace resonant
