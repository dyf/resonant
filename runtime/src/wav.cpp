// WAV files (resonant/wav.hpp), byte for byte as src/core/wav.js writes them.
#include "resonant/wav.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace resonant {

std::vector<std::uint8_t> wavBytes(const std::vector<const std::vector<float> *> &ch, std::uint32_t rate, unsigned bits) {
  if (ch.empty()) throw std::invalid_argument("wav: no channels");
  if (bits != 16 && bits != 24 && bits != 32) throw std::invalid_argument("wav: bits are 16, 24 or 32");
  if (std::uint64_t(ch[0]->size()) * ch.size() * (bits / 8) > 0xffffffffull - 36) throw std::invalid_argument("too long for a WAV file (4 GB at most)");
  const std::uint32_t C = std::uint32_t(ch.size()), N = std::uint32_t(ch[0]->size()), bps = bits / 8, data = N * C * bps;
  for (const std::vector<float> *c : ch)
    if (c->size() != N) throw std::invalid_argument("wav: channels of different lengths");
  const bool flt = bits == 32;
  std::vector<std::uint8_t> b(44 + std::size_t(data));
  const auto u16 = [&](std::size_t o, std::uint32_t v) { b[o] = std::uint8_t(v); b[o + 1] = std::uint8_t(v >> 8); };
  const auto u32 = [&](std::size_t o, std::uint32_t v) { u16(o, v & 0xffff); u16(o + 2, v >> 16); };
  std::memcpy(&b[0], "RIFF", 4); u32(4, 36 + data); std::memcpy(&b[8], "WAVE", 4);
  std::memcpy(&b[12], "fmt ", 4); u32(16, 16); u16(20, flt ? 3 : 1); u16(22, C);
  u32(24, rate); u32(28, rate * C * bps); u16(32, C * bps); u16(34, bits);
  std::memcpy(&b[36], "data", 4); u32(40, data);
  const double full = std::ldexp(1.0, int(bits) - 1) - 1;
  std::size_t o = 44;
  for (std::uint32_t i = 0; i < N; i++)
    for (std::uint32_t c = 0; c < C; c++, o += bps) {
      const float x = (*ch[c])[i];
      if (flt) { std::uint32_t v; std::memcpy(&v, &x, 4); u32(o, v); continue; }
      // Math.round, then clamped
      const double q = std::max(-full - 1, std::min(full, std::floor(double(x) * full + 0.5)));
      const std::int32_t v = std::int32_t(q);
      b[o] = std::uint8_t(v); b[o + 1] = std::uint8_t(v >> 8);
      if (bits == 24) b[o + 2] = std::uint8_t(v >> 16);
    }
  return b;
}

}  // namespace resonant
