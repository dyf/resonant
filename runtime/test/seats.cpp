// A core each (Pool::onOwnCore, docs/native.md, step 12), natively: two threads inside it at once are kept to cores with
// no hardware thread in common, and each thread may run where it could before once it is out, an exception included.
// Exits 0 if so, 1 if not. Run by test/native/test_threads.py.
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <thread>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#elif defined(__linux__)
#include <sched.h>
#endif

#include "resonant/pool.hpp"

using resonant::Pool;

namespace {

// where the calling thread may run: its processor group, then a flag a CPU
std::vector<unsigned> allowed() {
  std::vector<unsigned> out;
#if defined(_WIN32)
  GROUP_AFFINITY a{};
  GetThreadGroupAffinity(GetCurrentThread(), &a);
  out.push_back(a.Group);
  for (unsigned c = 0; c < 64; c++) out.push_back(unsigned(std::uint64_t(a.Mask) >> c & 1));
#elif defined(__linux__)
  cpu_set_t s;
  CPU_ZERO(&s);
  sched_getaffinity(0, sizeof s, &s);
  out.push_back(0);
  for (unsigned c = 0; c < CPU_SETSIZE; c++) out.push_back(CPU_ISSET(c, &s) ? 1 : 0);
#endif
  return out;
}

unsigned count(const std::vector<unsigned> &a) {
  unsigned n = 0;
  for (std::size_t i = 1; i < a.size(); i++) n += a[i];
  return n;
}

bool share(const std::vector<unsigned> &a, const std::vector<unsigned> &b) {
  if (a[0] != b[0]) return false;
  for (std::size_t i = 1; i < a.size(); i++)
    if (a[i] && b[i]) return true;
  return false;
}

}  // namespace

int main() {
  const std::vector<unsigned> all = allowed();
  // two cores at least, however many hardware threads each has
  if (all.empty() || count(all) < 4) {
    std::puts("skip: fewer than 4 CPUs");
    return 0;
  }
  bool ok = true;
  for (int round = 0; round < 200 && ok; round++) {
    std::vector<unsigned> in[2], after[2];
    std::atomic<int> inside{0};
    std::thread t[2];
    for (int i = 0; i < 2; i++)
      t[i] = std::thread([&, i] {
        const auto body = [&] {
          in[i] = allowed();
          inside++;
          while (inside.load() < 2) std::this_thread::yield();   // both in at once
          if (round % 2) throw std::runtime_error("out by an exception");
        };
        try {
          Pool::onOwnCore(body, round % 4 < 2);
        } catch (const std::runtime_error &) {
        }
        after[i] = allowed();
      });
    for (std::thread &x : t) x.join();
    if (share(in[0], in[1])) ok = false, std::printf("round %d: two threads on one core\n", round);
    for (int i = 0; i < 2; i++) {
      if (count(in[i]) >= count(all)) ok = false, std::printf("round %d: a thread not kept to a core\n", round);
      if (after[i] != all) ok = false, std::printf("round %d: a thread not put back\n", round);
    }
  }
  std::puts(ok ? "ok" : "FAILED");
  return ok ? 0 : 1;
}
