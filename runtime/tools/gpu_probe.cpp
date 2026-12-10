// What WebGPU the runtime finds (docs/native.md, module 10): the adapter, its backend, its limits for the kernels.
// Natively on Dawn (build/dawn.js), under Emscripten on emdawnwebgpu (navigator.gpu: the browser's, or in Node the
// webgpu package's). Exit status 0 with an adapter, 1 without.
//
// Callbacks only, never a blocking wait: natively the loop pumps wgpuInstanceProcessEvents; under Emscripten the
// callbacks come from the JavaScript event loop, after main has returned.
#include <cstdio>
#include <cstdlib>
#include <webgpu/webgpu.h>
#ifdef __EMSCRIPTEN__
#include <emscripten.h>
#endif

namespace {
WGPUInstance instance;
int status = 1;
#ifndef __EMSCRIPTEN__
bool done = false;
#endif

void report(WGPUAdapter a) {
  WGPUAdapterInfo info = WGPU_ADAPTER_INFO_INIT;
  wgpuAdapterGetInfo(a, &info);
  WGPULimits lim = WGPU_LIMITS_INIT;
  wgpuAdapterGetLimits(a, &lim);
  std::printf("adapter: %.*s (%.*s)\nbackend: %d\nsubgroups: %s, %u-%u\nworkgroup: %u invocations, %u bytes\n",
              (int)info.device.length, info.device.data ? info.device.data : "", (int)info.description.length,
              info.description.data ? info.description.data : "", (int)info.backendType,
              wgpuAdapterHasFeature(a, WGPUFeatureName_Subgroups) ? "yes" : "no", info.subgroupMinSize, info.subgroupMaxSize,
              lim.maxComputeInvocationsPerWorkgroup, lim.maxComputeWorkgroupStorageSize);
  wgpuAdapterInfoFreeMembers(info);
}

void onAdapter(WGPURequestAdapterStatus s, WGPUAdapter a, WGPUStringView msg, void *, void *) {
  if (s == WGPURequestAdapterStatus_Success) {
    report(a);
    status = 0;
  } else {
    std::printf("no adapter: %.*s\n", (int)msg.length, msg.data ? msg.data : "");
  }
#ifdef __EMSCRIPTEN__
  emscripten_force_exit(status);
#else
  done = true;
#endif
}
}  // namespace

int main() {
  instance = wgpuCreateInstance(nullptr);
  if (!instance) { std::puts("no WebGPU instance"); return 1; }
  WGPURequestAdapterOptions o = WGPU_REQUEST_ADAPTER_OPTIONS_INIT;
  o.powerPreference = WGPUPowerPreference_HighPerformance;
  WGPURequestAdapterCallbackInfo cb = WGPU_REQUEST_ADAPTER_CALLBACK_INFO_INIT;
  cb.mode = WGPUCallbackMode_AllowSpontaneous;
  cb.callback = onAdapter;
  wgpuInstanceRequestAdapter(instance, &o, cb);
#ifdef __EMSCRIPTEN__
  emscripten_exit_with_live_runtime();
#else
  while (!done) wgpuInstanceProcessEvents(instance);
  return status;
#endif
}
