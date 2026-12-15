// A grid voice's batches as several parts at once (resonant/crew.hpp).
#include "resonant/crew.hpp"

#include <algorithm>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#include <immintrin.h>
#define RESONANT_PAUSE() _mm_pause()
#elif defined(__aarch64__)
#define RESONANT_PAUSE() __asm__ volatile("yield")
#else
#define RESONANT_PAUSE() ((void)0)   // WebAssembly: none
#endif

namespace resonant {

namespace {
thread_local Crew *owned = nullptr;
}  // namespace

Crew *Crew::current() { return owned; }
Crew *Crew::own(Crew *c) {
  Crew *was = owned;
  owned = c;
  return was;
}

void Crew::open() {
  joined_.store(0, std::memory_order_relaxed);
  left_.store(0, std::memory_order_relaxed);
  shared_.store(0, std::memory_order_relaxed);
  closed_.store(false, std::memory_order_release);
}

void Crew::close() { closed_.store(true, std::memory_order_release); }

void Crew::sync(void *crew) {
  Crew &c = *static_cast<Crew *>(crew);
  const unsigned nt = c.nt_.load(std::memory_order_relaxed);
  const unsigned round = c.round_.load(std::memory_order_acquire);
  if (c.count_.fetch_add(1, std::memory_order_acq_rel) + 1 == nt) {
    c.count_.store(0, std::memory_order_relaxed);   // (before the round moves: no one arrives at the next till then)
    c.round_.store(round + 1, std::memory_order_release);
  } else {
    while (c.round_.load(std::memory_order_acquire) == round) RESONANT_PAUSE();
  }
}

unsigned Crew::run(unsigned (*runPart)(void *, unsigned, unsigned, void (*)(void *), void *), void *S) {
  // the helpers here now: they take part in this batch, whoever comes later in the next
  const unsigned nt = std::min(MOST, 1 + joined_.load(std::memory_order_acquire));
  if (nt == 1) return runPart(S, 0, 1, nullptr, nullptr);
  const std::uint32_t s = seq_.load(std::memory_order_relaxed);
  seq_.store(s + 1, std::memory_order_relaxed);   // odd: being written
  std::atomic_thread_fence(std::memory_order_release);
  fn_.store(runPart, std::memory_order_relaxed);
  S_.store(S, std::memory_order_relaxed);
  nt_.store(nt, std::memory_order_relaxed);
  count_.store(0, std::memory_order_relaxed);
  left_.store(nt - 1, std::memory_order_relaxed);
  seq_.store(s + 2, std::memory_order_release);   // even: on offer
  const unsigned got = runPart(S, 0, nt, &Crew::sync, this);
  // every part done before the state is the owner's again
  while (left_.load(std::memory_order_acquire)) RESONANT_PAUSE();
  shared_.fetch_add(1, std::memory_order_relaxed);
  return got;
}

void Crew::help() {
  // the batch on offer before joining: any batch that counts this helper is offered after it
  std::uint32_t seen = seq_.load(std::memory_order_acquire);
  if (closed_.load(std::memory_order_acquire)) return;
  const unsigned id = joined_.fetch_add(1, std::memory_order_acq_rel) + 1;
  if (id >= MOST) return;   // never in a batch
  for (;;) {
    std::uint32_t s = seq_.load(std::memory_order_acquire);
    if (s == seen || (s & 1u)) {
      if (closed_.load(std::memory_order_acquire)) return;
      RESONANT_PAUSE();
      continue;
    }
    const auto fn = fn_.load(std::memory_order_relaxed);
    void *const S = S_.load(std::memory_order_relaxed);
    const unsigned nt = nt_.load(std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_acquire);
    if (seq_.load(std::memory_order_relaxed) != s) continue;   // rewritten as it was read: again
    seen = s;
    if (id >= nt) continue;   // joined after it began: the next
    fn(S, id, nt, &Crew::sync, this);
    left_.fetch_sub(1, std::memory_order_acq_rel);
  }
}

}  // namespace resonant
