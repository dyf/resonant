# The engine's runtime in C++ (docs/native.md, step 3). Built two ways:
#
#   natively (clang):   cmake -S runtime -B build-native -G Ninja && cmake --build build-native
#   Emscripten:         emcmake cmake -S runtime -B build-wasm -G Ninja && cmake --build build-wasm
#
# (npm run runtime does both.) It needs the compiler's output in ../dist (npm run build): kit_specs.inc,
# kit_geometry.inc, kit_control.inc, kit_instruments.inc, and kit.c (the kernels and the DSP's per-sample C) with kit.h.
cmake_minimum_required(VERSION 3.24)
project(resonant LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(KIT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../dist" CACHE PATH "the compiler's output (kit_specs.inc, kit.c)")
if(NOT EXISTS "${KIT_DIR}/kit_specs.inc")
  message(FATAL_ERROR "${KIT_DIR}/kit_specs.inc is missing: run npm run build first")
endif()

# the kernels: the same C, built as each target's own build does it. In WebAssembly, the page's compiler's object
# (KIT_OBJECT, which build/runtime.js makes as build/build.js does: the very same kernels as the page); natively,
# as build/native.js does.
set(KIT_OBJECT "" CACHE FILEPATH "the kernels compiled already (WebAssembly)")
if(KIT_OBJECT)
  set(KIT_SOURCES "${KIT_OBJECT}")
else()
  add_library(kit OBJECT "${KIT_DIR}/kit.c")
  if(EMSCRIPTEN)
    target_compile_options(kit PRIVATE -O3 -msimd128 -mbulk-memory -ffast-math)
  else()
    set(KIT_ARCH "x86-64-v3" CACHE STRING "the kernels' -march")
    target_compile_options(kit PRIVATE -O3 -march=${KIT_ARCH} -ffast-math)
  endif()
  set(KIT_SOURCES $<TARGET_OBJECTS:kit>)
endif()

add_library(resonant STATIC src/spec.cpp src/params.cpp src/grid.cpp src/dsp.cpp src/core.cpp src/modes.cpp src/coupling.cpp
  src/modal.cpp src/assembly.cpp src/kick.cpp src/strings.cpp src/sim.cpp src/instruments.cpp src/json.cpp src/session.cpp ${KIT_SOURCES})
target_include_directories(resonant PUBLIC include PRIVATE "${KIT_DIR}")
# no fused multiply-adds: the runtime computes as JavaScript does, step by IEEE-rounded step (src/lang/geometry.js hypot)
target_compile_options(resonant PRIVATE -Wall -Wextra -Werror -ffp-contract=off)

# what the runtime costs on top of the kernels (runtime/bench/bench.cpp): native only
if(NOT EMSCRIPTEN)
  add_executable(runtime_bench bench/bench.cpp)
  target_link_libraries(runtime_bench PRIVATE resonant)
  target_include_directories(runtime_bench PRIVATE "${KIT_DIR}")
  target_compile_options(runtime_bench PRIVATE -Wall -Wextra -Werror)
  if(MINGW)
    target_link_options(runtime_bench PRIVATE -static)   # runs without the toolchain's DLLs on PATH
  endif()
endif()

# a score to a WAV file with the C++ runtime (runtime/tools/render.cpp): native only
if(NOT EMSCRIPTEN)
  add_executable(resonant-render tools/render.cpp)
  target_link_libraries(resonant-render PRIVATE resonant)
  target_compile_options(resonant-render PRIVATE -Wall -Wextra -Werror)
  if(MINGW)
    target_link_options(resonant-render PRIVATE -static)
  endif()
endif()

# the differential tests' entry points (test/runtime): an ES module for Node
if(EMSCRIPTEN)
  add_executable(runtime_test test/api.cpp)
  target_link_libraries(runtime_test PRIVATE resonant)
  target_compile_options(runtime_test PRIVATE -Wall -Wextra -Werror)
  set_target_properties(runtime_test PROPERTIES SUFFIX ".mjs" RUNTIME_OUTPUT_DIRECTORY "${KIT_DIR}/runtime")
  target_link_options(runtime_test PRIVATE -sMODULARIZE -sEXPORT_ES6 -sENVIRONMENT=node -sALLOW_MEMORY_GROWTH
    "-sEXPORTED_FUNCTIONS=_malloc,_free" -sEXPORTED_RUNTIME_METHODS=HEAPU8,HEAPF32,HEAPF64,HEAPU32,UTF8ToString,stringToNewUTF8)
endif()
