// WAV files as the renders are written (src/core/wav.js wavBytes): float32 (format 3), or 16- or 24-bit PCM.
#pragma once
#include <cstdint>
#include <vector>

namespace resonant {

/** The channels (each as long as the first) interleaved into a WAV file; bits 32 (float), 24 or 16. */
std::vector<std::uint8_t> wavBytes(const std::vector<const std::vector<float> *> &ch, std::uint32_t rate, unsigned bits);

}  // namespace resonant
