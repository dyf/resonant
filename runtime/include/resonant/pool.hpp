// A small thread pool for the mix (docs/native.md, step 6): run(n, f) calls f(0) .. f(n - 1) across its threads and
// the calling thread, each index taken by whichever thread is free first, and returns when every call has. Callers
// keep their results apart by index and combine them afterwards in a fixed order, so the output never depends on
// which thread ran what. Under Emscripten (no wasm threads in the page) and with one thread, everything runs on the
// calling thread.
#pragma once
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace resonant {

class Pool {
 public:
  /** threads: how many run at once, the caller's included (0: one per hardware thread). */
  explicit Pool(unsigned threads);
  ~Pool();
  Pool(const Pool &) = delete;
  Pool &operator=(const Pool &) = delete;
  /** How many threads run at once, the caller's included. */
  unsigned size() const { return unsigned(workers_.size()) + 1; }
  /** f(i) for every i in [0, n) (n below 2^20), across the pool; returns when all are done. An exception from f is
   * rethrown here. */
  void run(unsigned n, const std::function<void(unsigned)> &f);
  /** f() once on every thread that comes before `over()` holds, the calling thread's first; returns when it holds and every
   * f begun is done. For work the threads share out themselves: one that finds nothing to do leaves its place to no one, and
   * one that is still waking may come late. Whoever makes over() true calls stir(). */
  void each(const std::function<void()> &f, const std::function<bool()> &over);
  void stir();
  /** The machine's hardware threads (at least 1). */
  static unsigned hardware();
  /** The cache domain (the cores sharing a last-level cache: one of a Ryzen's dies) the calling thread runs on, from
   * 0; 0 where the platform does not say. The pool's own threads each stay on one domain, spread across them, so a
   * voice split across threads (resonant/crew.hpp) can take helpers only from its own: across two dies its barriers
   * cost more than the split saves (docs/native.md, step 12). */
  static unsigned here();
  /** How many cache domains the machine has (at least 1). */
  static unsigned domains();
  /** Calls f with the calling thread on a core of its own: one that no other thread is on by this call (the one it is
   * on, if free), then back as it was. Its cache domain's, or with `anywhere` whichever domain's has the most free (its
   * own, if as many), or `domain`'s if one is given. Where every core is taken, and off Windows, just calls f. For the mix's voices: a
   * split voice's parts two to a core (its two hardware threads) are hardly faster than one, its barriers wait for the
   * slowest, and another voice beside a part slows it the same way. */
  static void onOwnCore(const std::function<void()> &f, bool anywhere = false, int domain = -1);
  /** How many of this pool's threads each cache domain can run at once with a core to each (where the platform does not
   * say what the cores are: how many threads it has). */
  const std::vector<unsigned> &seats() const { return seats_; }

 private:
  void work();
  void take(std::uint64_t run);
  std::uint64_t start(unsigned n, const std::function<void(unsigned)> &f, bool once);
  std::vector<std::thread> workers_;
  std::vector<unsigned> seats_;
  std::mutex m_;
  std::condition_variable wake_, done_;
  const std::function<void(unsigned)> *f_ = nullptr;
  // the run's number, its count and the next index, in one word: a worker still on an earlier run sees another
  // number and takes nothing (bits 40-63 the run, 20-39 the count, 0-19 the next index)
  std::atomic<std::uint64_t> state_{0};
  std::atomic<unsigned> left_{0};
  std::uint64_t run_ = 0;   // (under m_) the run going on, for workers that wake
  bool stop_ = false;
  std::atomic<bool> once_{false};   // each(): a thread takes one index of the run, no more
  std::exception_ptr error_;
};

}  // namespace resonant
