// A crew (docs/native.md, step 12): one grid voice's batches run as several parts at once, on the thread that renders
// the voice (the owner) and helpers the mixer gives it for the block. The kernels cut the grid into fixed bands
// (src/engine/c.js runPart), so the bits never depend on how many parts ran: a batch takes the owner and every helper
// that has arrived by the time it starts. A helper that comes late, or after the block, takes part in what is left or
// nothing, so the crew never waits on a thread the pool has not handed it.
#pragma once
#include <atomic>
#include <cstdint>

#include "resonant/spec.hpp"

namespace resonant {

class Crew {
 public:
  /** Most parts a batch runs as (the kernels' bands, KIT_NB = 12, split evenly up to 6 ways). */
  static constexpr unsigned MOST = 6;

  /** A block begins: no helpers yet, none closed out. (Before the pool hands out the block's work.) */
  void open();
  /** The block is over (the owner, after its voice's block): helpers leave, and late ones take nothing. */
  void close();
  /** A helper's whole block: take part in every batch until the owner closes. */
  void help();
  /** The owner: one batch as runPart's parts, this thread part 0. Returns what part 0 returned (the samples made). */
  unsigned run(unsigned (*runPart)(void *, unsigned, unsigned, void (*)(void *), void *), void *S);

  /** The crew the calling thread owns while it renders its voice (the mixer sets it around the voice's block), or
   * nullptr: Core::runBlock runs through it. */
  static Crew *current();
  /** Sets the calling thread's crew; returns the one it replaces. */
  static Crew *own(Crew *c);

  /** Batches run with more than one part since open (tests and measurements). */
  unsigned shared() const { return shared_.load(std::memory_order_relaxed); }

 private:
  static void sync(void *crew);   // the barrier between a batch's phases
  // the batch on offer: a seqlock (odd while the owner writes it), its function, state and part count
  std::atomic<std::uint32_t> seq_{0};
  std::atomic<unsigned (*)(void *, unsigned, unsigned, void (*)(void *), void *)> fn_{nullptr};
  std::atomic<void *> S_{nullptr};
  std::atomic<unsigned> nt_{1};
  std::atomic<unsigned> joined_{0};   // helpers arrived this block (their ids are 1, 2, ...)
  std::atomic<unsigned> left_{0};     // helpers still on the batch
  std::atomic<bool> closed_{true};
  std::atomic<unsigned> shared_{0};
  // the barrier: arrivals this round, and the round
  alignas(64) std::atomic<unsigned> count_{0};
  alignas(64) std::atomic<unsigned> round_{0};
};

}  // namespace resonant
