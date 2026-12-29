// How long a step a cymbal's bending takes: what its spec (plate_spec.hpp) and its step (plate_step.hpp) both go by.
#pragma once

namespace resonant {

/** The stiffness a step, mu, that the plain bending is stable at, at most: mu^2 times its largest eigenvalue, 64, stays under 4. A longer
 * step takes the corrected one (plate_step.hpp, Corrected). */
inline constexpr double PLAIN_MOST = 0.2375;
/** The longest step the corrected one is for: a 96 x 96 hi-hat's or a 52 x 52 crash's, at one step a 48 kHz sample. */
inline constexpr double CORRECTED_MOST = 0.65;

}  // namespace resonant
