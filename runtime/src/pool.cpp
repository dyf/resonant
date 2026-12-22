// The mix's thread pool (resonant/pool.hpp).
#include "resonant/pool.hpp"
#include "resonant/floatmode.hpp"
#include <algorithm>
#include <bit>
#include <memory>
#include <stdexcept>

#if defined(_WIN32)
#include <windows.h>
#elif defined(__linux__)
#include <sched.h>
#include <fstream>
#include <sstream>
#include <string>
#endif

namespace resonant {

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#include <immintrin.h>
#define RESONANT_POOL_PAUSE() _mm_pause()
#elif defined(__aarch64__)
#define RESONANT_POOL_PAUSE() __asm__ volatile("yield")
#else
#define RESONANT_POOL_PAUSE() ((void)0)
#endif

namespace {
constexpr std::uint64_t MASK = (1u << 20) - 1;
constexpr int SPIN = 4000;   // pauses before a worker sleeps

// The machine's cache domains, found once: natively on Windows and Linux; elsewhere one.
struct Domains {
#if defined(_WIN32)
  std::vector<GROUP_AFFINITY> masks;
  std::vector<GROUP_AFFINITY> cores;   // each core's hardware threads
  Domains() {
    each(RelationCache, [&](const auto &e) { if (e.Cache.Level == 3) masks.push_back(e.Cache.GroupMask); });
    each(RelationProcessorCore, [&](const auto &e) { cores.push_back(e.Processor.GroupMask[0]); });
  }
  template <class F> static void each(LOGICAL_PROCESSOR_RELATIONSHIP what, const F &f) {
    DWORD len = 0;
    GetLogicalProcessorInformationEx(what, nullptr, &len);
    std::vector<char> buf(len);
    if (!len || !GetLogicalProcessorInformationEx(what, reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *>(buf.data()), &len)) return;
    for (DWORD at = 0; at < len;) {
      const auto *e = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *>(buf.data() + at);
      if (e->Relationship == what) f(*e);
      at += e->Size;
    }
  }
  // the core the calling thread is on (cores.size(): not known)
  unsigned core() const {
    PROCESSOR_NUMBER pn;
    GetCurrentProcessorNumberEx(&pn);
    unsigned c = 0;
    while (c < cores.size() && !(cores[c].Group == pn.Group && (cores[c].Mask >> pn.Number & 1))) c++;
    return c;
  }
  // whether a core is in domain d
  bool in(unsigned c, unsigned d) const {
    return masks.size() < 2 || (masks[d].Group == cores[c].Group && (masks[d].Mask & cores[c].Mask));
  }
  unsigned count() const { return masks.empty() ? 1 : unsigned(masks.size()); }
  unsigned here() const {
    if (masks.size() < 2) return 0;
    PROCESSOR_NUMBER pn;
    GetCurrentProcessorNumberEx(&pn);
    for (unsigned d = 0; d < masks.size(); d++)
      if (masks[d].Group == pn.Group && (masks[d].Mask >> pn.Number & 1)) return d;
    return 0;
  }
  unsigned width(unsigned d) const { return masks.size() < 2 ? 1 : unsigned(std::popcount(std::uint64_t(masks[d].Mask))); }
  using Was = GROUP_AFFINITY;
  // the calling thread onto domain d; what it was, for back()
  Was stay(unsigned d) const {
    Was was{};
    if (masks.size() < 2) return was;
    GROUP_AFFINITY a = masks[d % masks.size()];
    SetThreadGroupAffinity(GetCurrentThread(), &a, &was);
    return was;
  }
  void back(Was was) const {
    if (masks.size() >= 2 && was.Mask) SetThreadGroupAffinity(GetCurrentThread(), &was, nullptr);
  }
  // the calling thread onto a core (false: not allowed there, as when the process is kept to others), and back
  bool settle(unsigned c, Was &was) const { return SetThreadGroupAffinity(GetCurrentThread(), &cores[c], &was) != 0; }
  void leave(const Was &was) const { SetThreadGroupAffinity(GetCurrentThread(), &was, nullptr); }
#elif defined(__linux__)
  std::vector<int> domainOf;      // each CPU's domain
  std::vector<cpu_set_t> sets;    // each domain's CPUs
  std::vector<cpu_set_t> cores;   // each core's CPUs (its hardware threads)
  cpu_set_t allowed;              // where the process may run (as the thread that asked first)
  // the CPUs of a list as the kernel writes it ("0-3,8")
  static cpu_set_t parse(const std::string &list) {
    cpu_set_t s;
    CPU_ZERO(&s);
    std::stringstream in(list);
    for (std::string r; std::getline(in, r, ',');) {
      const auto dash = r.find('-');
      const int a = std::stoi(r), b = dash == std::string::npos ? a : std::stoi(r.substr(dash + 1));
      for (int x = a; x <= b && x < CPU_SETSIZE; x++) CPU_SET(x, &s);
    }
    return s;
  }
  Domains() {
    if (sched_getaffinity(0, sizeof(cpu_set_t), &allowed) != 0) CPU_ZERO(&allowed);
    std::vector<std::string> seen, seenCores;
    for (int c = 0; c < int(std::thread::hardware_concurrency()) && c < CPU_SETSIZE; c++) {
      std::ifstream f("/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/thread_siblings_list");
      std::string list;
      if (!f || !std::getline(f, list) || std::find(seenCores.begin(), seenCores.end(), list) != seenCores.end()) continue;
      seenCores.push_back(list);
      cores.push_back(parse(list));
    }
    for (int c = 0; c < CPU_SETSIZE; c++) {
      std::ifstream f("/sys/devices/system/cpu/cpu" + std::to_string(c) + "/cache/index3/shared_cpu_list");
      if (!f) {
        if (c >= int(std::thread::hardware_concurrency())) break;
        domainOf.push_back(0);
        continue;
      }
      std::string list;
      std::getline(f, list);
      unsigned d = unsigned(std::find(seen.begin(), seen.end(), list) - seen.begin());
      if (d == seen.size()) {
        seen.push_back(list);
        sets.push_back(parse(list));
      }
      domainOf.push_back(int(d));
    }
  }
  unsigned count() const { return sets.empty() ? 1 : unsigned(sets.size()); }
  unsigned here() const {
    if (sets.size() < 2) return 0;
    const int c = sched_getcpu();
    return c >= 0 && c < int(domainOf.size()) ? unsigned(domainOf[c]) : 0;
  }
  unsigned width(unsigned d) const { return sets.size() < 2 ? 1 : unsigned(CPU_COUNT(&sets[d])); }
  struct Was {
    cpu_set_t set;
    bool ok = false;
  };
  Was stay(unsigned d) const {
    Was was;
    if (sets.size() < 2) return was;
    was.ok = sched_getaffinity(0, sizeof(cpu_set_t), &was.set) == 0;
    sched_setaffinity(0, sizeof(cpu_set_t), &sets[d % sets.size()]);
    return was;
  }
  void back(const Was &was) const {
    if (was.ok) sched_setaffinity(0, sizeof(cpu_set_t), &was.set);
  }
  unsigned core() const {
    const int at = sched_getcpu();
    unsigned c = 0;
    while (c < cores.size() && !(at >= 0 && CPU_ISSET(at, &cores[c]))) c++;
    return c;
  }
  bool in(unsigned c, unsigned d) const {
    if (sets.size() < 2) return true;
    cpu_set_t both;
    CPU_AND(&both, &cores[c], &sets[d]);
    return CPU_COUNT(&both) > 0;
  }
  // (only where the process may run)
  bool settle(unsigned c, Was &was) const {
    if (sched_getaffinity(0, sizeof(cpu_set_t), &was.set) != 0) return false;
    cpu_set_t both;
    CPU_AND(&both, &cores[c], &allowed);
    was.ok = CPU_COUNT(&both) > 0 && sched_setaffinity(0, sizeof(cpu_set_t), &both) == 0;
    return was.ok;
  }
  void leave(const Was &was) const { back(was); }
#else
  unsigned count() const { return 1; }
  unsigned here() const { return 0; }
  unsigned width(unsigned) const { return 1; }
  struct Was {};
  Was stay(unsigned) const { return {}; }
  void back(Was) const {}
  std::vector<int> cores;
  unsigned core() const { return 0; }
  bool in(unsigned, unsigned) const { return false; }
  bool settle(unsigned, Was &) const { return false; }
  void leave(const Was &) const {}
#endif
  // the pool's thread i's domain (0: the caller's): the domains filled in turn, so that a few threads share one
  unsigned of(unsigned i) const {
    const unsigned D = count();
    if (D < 2) return 0;
    unsigned total = 0;
    for (unsigned d = 0; d < D; d++) total += width(d);
    i %= total;
    for (unsigned d = 0; d < D; d++) {
      if (i < width(d)) return d;
      i -= width(d);
    }
    return 0;
  }
};

const Domains &machine() {
  static const Domains d;
  return d;
}
}  // namespace

void Pool::onOwnCore(const std::function<void()> &f, bool anywhere) {
  const Domains &m = machine();
  const unsigned n = unsigned(m.cores.size());
  static const std::unique_ptr<std::atomic<bool>[]> taken(new std::atomic<bool>[n ? n : 1]());
  struct Seat {
    const Domains &m;
    unsigned core;
    Domains::Was was{};
    bool sat = false;
    // true: core c is the calling thread's now
    bool sit(unsigned c) {
      if (taken[c].exchange(true, std::memory_order_acq_rel)) return false;
      core = c;
      sat = m.settle(c, was);
      if (!sat) taken[c].store(false, std::memory_order_release);
      return sat;
    }
    ~Seat() {
      if (!sat) return;
      m.leave(was);
      taken[core].store(false, std::memory_order_release);
    }
  } seat{m, 0};
  if (n > 1) {
    const unsigned at = m.core();
    unsigned d = m.here();
    if (anywhere && m.count() > 1) {
      const auto free = [&](unsigned dom) {
        unsigned k = 0;
        for (unsigned c = 0; c < n; c++) k += m.in(c, dom) && !taken[c].load(std::memory_order_relaxed);
        return k;
      };
      unsigned most = free(d);
      for (unsigned o = 0; o < m.count(); o++)
        if (const unsigned k = free(o); k > most) most = k, d = o;
    }
    if (at >= n || !m.in(at, d) || !seat.sit(at))
      for (unsigned c = 0; c < n; c++)
        if (c != at && m.in(c, d) && seat.sit(c)) break;
  }
  f();
}

unsigned Pool::here() { return machine().here(); }
unsigned Pool::domains() { return machine().count(); }

unsigned Pool::hardware() {
#ifdef __EMSCRIPTEN__
  return 1;
#else
  const unsigned n = std::thread::hardware_concurrency();
  return n ? n : 1;
#endif
}

Pool::Pool(unsigned threads) {
#ifndef __EMSCRIPTEN__
  const unsigned n = threads ? threads : hardware();
  // each worker on one cache domain, the first filled first (the caller's thread too, while it runs: run)
  for (unsigned i = 1; i < n; i++) workers_.emplace_back([this, i] {
    machine().stay(machine().of(i));
    work();
  });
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
  const FloatMode mode;   // a new thread may inherit its maker's
  std::uint64_t seen = 0;
  for (;;) {
    // a while awake first (about 50 us): the mix's runs come one after another, and a voice split across threads
    // starts at once, with the threads awake then (resonant/crew.hpp)
    for (int spin = 0; spin < SPIN; spin++) {
      const std::uint64_t s = state_.load(std::memory_order_acquire);
      if ((s >> 40) != (seen & 0xffffff) && (s & MASK) < ((s >> 20) & MASK)) break;
      RESONANT_POOL_PAUSE();
    }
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
  // the caller's thread on the first domain while it takes part (as thread 0), then back as it was
  struct Hold {
    Domains::Was was = machine().stay(0);
    ~Hold() { machine().back(was); }
  } hold;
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
