// The crew's late helper (docs/native.md, step 12), natively: a helper that joins after the owner has counted a
// batch's parts, but before it offers the batch, must sit that batch out and take part in the next. No render reaches
// that window on its own (a few instructions wide), so the test holds it open (Crew::beforeOffer, built in only here)
// and sends the late helper in while it is. Exits 0 if every batch ran as exactly the parts it was counted for, 1 if
// not, 3 if it hung (a part too many breaks the barrier). Run by test/native/test_threads.py.
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <thread>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#elif defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

#include "resonant/crew.hpp"
#include "resonant/pool.hpp"

using resonant::Crew;

namespace {

// CPUs 0, 1, 2: one cache domain on any machine (a helper joins only an owner on its own)
void pin(unsigned cpu) {
#if defined(_WIN32)
  SetThreadAffinityMask(GetCurrentThread(), DWORD_PTR(1) << cpu);
#elif defined(__linux__)
  cpu_set_t s;
  CPU_ZERO(&s);
  CPU_SET(cpu, &s);
  pthread_setaffinity_np(pthread_self(), sizeof s, &s);
#else
  (void)cpu;
#endif
}

struct Call {
  unsigned batch, id, nt;
};
struct Batch {
  unsigned n = 0;   // which batch (the owner sets it before each)
  std::mutex m;
  std::vector<Call> calls;
};

// a batch's part: says who it was, then three phases with a barrier after each, as a coupled grid's step
unsigned part(void *S, unsigned id, unsigned nt, void (*sync)(void *), void *ctx) {
  Batch &b = *static_cast<Batch *>(S);
  {
    std::lock_guard lk(b.m);
    b.calls.push_back({b.n, id, nt});
  }
  for (int phase = 0; phase < 3; phase++)
    if (sync) sync(ctx);
  return id == 0 ? 128 : 0;
}

void waitFor(const Crew &c, unsigned joined) {
  while (c.joined() < joined) std::this_thread::yield();
}

Crew crew;
std::thread late;
bool held = false;   // the late helper was sent in while batch 1 was held

}  // namespace

int main() {
  if (std::thread::hardware_concurrency() < 3) {
    std::puts("skip: fewer than 3 CPUs");
    return 0;
  }
  std::thread([] {   // a part too many hangs the barrier: fail, don't wait forever
    std::this_thread::sleep_for(std::chrono::seconds(20));
    std::puts("hung");
    std::fflush(stdout);
    std::_Exit(3);
  }).detach();

  pin(0);
  Batch b;
  crew.open(2);
  crew.home(resonant::Pool::here());
  std::thread first([] {
    pin(1);
    crew.help();
  });
  waitFor(crew, 1);
  // batch 1: counted with the first helper (2 parts); the second joins while it is held, before it is offered
  Crew::beforeOffer = [](Crew &c, unsigned nt) {
    if (nt != 2 || held) return;
    held = true;
    late = std::thread([] {
      pin(2);
      crew.help();
    });
    waitFor(c, 2);
  };
  b.n = 1;
  const unsigned got1 = crew.run(part, &b);
  Crew::beforeOffer = nullptr;
  // batch 2: everyone
  b.n = 2;
  const unsigned got2 = crew.run(part, &b);
  crew.close();
  first.join();
  if (late.joinable()) late.join();

  bool ok = got1 == 128 && got2 == 128 && held && crew.most() == 3;
  unsigned seen[3][3] = {};   // [batch][id]
  for (const Call &c : b.calls) {
    std::printf("batch %u: part %u of %u\n", c.batch, c.id, c.nt);
    const unsigned want = c.batch == 1 ? 2 : 3;
    if (c.nt != want || c.id >= c.nt) ok = false;
    else seen[c.batch][c.id]++;
  }
  for (unsigned id = 0; id < 3; id++) {
    if (id < 2 && seen[1][id] != 1) ok = false;
    if (seen[2][id] != 1) ok = false;
  }
  if (seen[1][2]) ok = false;
  std::puts(ok ? "ok" : "FAILED");
  return ok ? 0 : 1;
}
