// The mix's thread pool (resonant/pool.hpp).
#include "resonant/pool.hpp"
#include <algorithm>
#include <stdexcept>

namespace resonant {

namespace {
constexpr std::uint64_t MASK = (1u << 20) - 1;
}  // namespace

// Under Emscripten without pthreads (the page's other modules) everything runs on the calling thread; with them (the
// mix worker's engine-mix.mjs) the pool is as natively, its threads Web Workers on shared memory.
#if defined(__EMSCRIPTEN__) && !defined(__EMSCRIPTEN_PTHREADS__)
#define RESONANT_NO_THREADS
#endif

unsigned Pool::hardware() {
#ifdef RESONANT_NO_THREADS
  return 1;
#else
  const unsigned n = std::thread::hardware_concurrency();
  return n ? n : 1;
#endif
}

Pool::Pool(unsigned threads) {
#ifndef RESONANT_NO_THREADS
  const unsigned n = threads ? threads : hardware();
  for (unsigned i = 1; i < n; i++) workers_.emplace_back([this] { work(); });
#else
  (void)threads;
#endif
}

Pool::~Pool() {
  {
    std::lock_guard lk(m_);
    stop_ = true;
  }
  wake_.notify_all();
  for (std::thread &t : workers_) t.join();
}

// take run `run`'s indices until none are left; the last to finish one wakes the caller
void Pool::take(std::uint64_t run) {
  for (;;) {
    std::uint64_t s = state_.load(std::memory_order_acquire);
    unsigned i;
    do {
      if ((s >> 40) != run) return;   // another run: not ours
      i = unsigned(s & MASK);
      if (i >= ((s >> 20) & MASK)) return;
    } while (!state_.compare_exchange_weak(s, s + 1, std::memory_order_acq_rel, std::memory_order_acquire));
    try {
      (*f_)(i);
    } catch (...) {
      std::lock_guard lk(m_);
      if (!error_) error_ = std::current_exception();
    }
    if (left_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
      std::lock_guard lk(m_);
      done_.notify_all();
    }
  }
}

void Pool::work() {
  std::uint64_t seen = 0;
  for (;;) {
    {
      std::unique_lock lk(m_);
      wake_.wait(lk, [&] { return run_ != seen || stop_; });
      if (stop_) return;
      seen = run_;
    }
    take(seen);
  }
}

void Pool::run(unsigned n, const std::function<void(unsigned)> &f) {
  if (n > MASK) throw std::invalid_argument("pool: too many calls in one run");
  if (!n) return;
  if (workers_.empty() || n == 1) {
    for (unsigned i = 0; i < n; i++) f(i);
    return;
  }
  std::uint64_t run;
  {
    std::lock_guard lk(m_);
    run = ++run_ & 0xffffff;
    run_ = run;
    f_ = &f;
    error_ = nullptr;
    left_.store(n);
    state_.store((run << 40) | (std::uint64_t(n) << 20), std::memory_order_release);
  }
  // only as many as there are calls for the others (a worker still busy from the last run sees this one on its way back)
  for (unsigned k = std::min<unsigned>(n - 1, unsigned(workers_.size())); k--;) wake_.notify_one();
  take(run);
  {
    std::unique_lock lk(m_);
    done_.wait(lk, [&] { return left_.load() == 0; });
    if (error_) std::rethrow_exception(error_);
  }
}

}  // namespace resonant
