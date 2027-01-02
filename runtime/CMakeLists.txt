# The engine's runtime in C++. Built two ways:
#
#   natively (clang):   cmake -S runtime -B build-native -G Ninja && cmake --build build-native
#   Emscripten:         emcmake cmake -S runtime -B build-wasm -G Ninja && cmake --build build-wasm
#
# (npm run runtime does both.) It needs ../dist/kit_instruments.inc and kit_wgsl.inc, which
# build/kit-data.js writes (npm run build): the controls the page shares with the engine, and the GPU's kernels as strings.
cmake_minimum_required(VERSION 3.24)
project(resonant LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
# clang's sanitizers in everything built (build/runtime.js address, thread; run by test/sanitize.py)
set(SANITIZE "" CACHE STRING "the -fsanitize= checks: address,undefined or thread")
if(SANITIZE)
  add_compile_options(-fsanitize=${SANITIZE} -fno-sanitize-recover=all -fno-omit-frame-pointer -g1)
  add_link_options(-fsanitize=${SANITIZE})
  # what a function never set is not a number: test/sanitize.py finds it in the sound
  add_compile_options(-ftrivial-auto-var-init=pattern)
endif()
set(KIT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../dist" CACHE PATH "where build/kit-data.js wrote kit_instruments.inc and kit_wgsl.inc")
if(NOT EXISTS "${KIT_DIR}/kit_instruments.inc")
  message(FATAL_ERROR "${KIT_DIR}/kit_instruments.inc is missing: run npm run build first")
endif()

# what runs every step and every sample: the instruments' steps, the DSP's blocks. The one part compiled with wide vectors and
# -ffast-math, by each target's own compiler (in WebAssembly Emscripten's clang: the fixtures, test/fixtures, were recorded from
# that build).
add_library(steps OBJECT src/drum_step.cpp src/drum_wires_step.cpp src/string_step.cpp src/piano_step.cpp src/piano_look.cpp
  src/membrane_step.cpp src/cymbal_step.cpp src/hihat_step.cpp src/dsp_blocks.c)
target_include_directories(steps PRIVATE include)
if(EMSCRIPTEN)   # (-fno-exceptions for engine.cpp's: every object of a module by the same way)
  # -fno-finite-math-only: the larger of two numbers by pmax, one machine instruction. Told that no number is ever a NaN, clang takes
  # WebAssembly's f32x4.max, which browsers build from some eight, to get NaNs right (a tenth of the hi-hat's time, more of the snare's)
  target_compile_options(steps PRIVATE -O3 -msimd128 -mbulk-memory -ffast-math -fno-finite-math-only $<$<COMPILE_LANGUAGE:CXX>:-fno-exceptions>)
else()
  set(KIT_ARCH "x86-64-v3" CACHE STRING "the steps' -march")
  # -mrecip=none: divide exactly. -ffast-math would take the CPU's approximate reciprocal and refine it once, and that
  # differs between CPU models by a last digit or two: 2.5% each of the hi-hat's damping a step (1 / (1 + 1.2e-6))
  target_compile_options(steps PRIVATE -O3 -march=${KIT_ARCH} -ffast-math -mrecip=none)
endif()
if(EMSCRIPTEN)   # (the shaped drum has no such choices to make, and its sums are the ones that rounded best)
  set_source_files_properties(src/membrane_step.cpp PROPERTIES COMPILE_OPTIONS -ffinite-math-only)
endif()
target_compile_options(steps PRIVATE -Wall -Wextra -Werror)
if(SANITIZE)   # (their checks keep clang from vectorizing the loops that ask for it: no matter there)
  target_compile_options(steps PRIVATE -Wno-pass-failed)
endif()

set(RESONANT_SOURCES src/spec.cpp src/drum_spec.cpp src/cymbal_spec.cpp src/hihat_spec.cpp src/hammered.cpp src/params.cpp src/grid.cpp src/dsp.cpp src/core.cpp src/grid_kernels.cpp src/ears.cpp src/shell.cpp src/eigh.cpp
  src/drum_head.cpp src/drum_wires.cpp src/drum_model.cpp src/drum_engine.cpp src/strings.cpp src/piano.cpp src/sim.cpp src/instruments.cpp src/physics.cpp src/json.cpp src/mixer.cpp src/room.cpp src/voices.cpp src/session.cpp src/offline.cpp src/wire.cpp src/wgsl.cpp src/pool.cpp src/crew.cpp src/wav.cpp src/midi.cpp src/score.cpp src/notation.cpp)
add_library(resonant STATIC ${RESONANT_SOURCES} $<TARGET_OBJECTS:steps>)
target_include_directories(resonant PUBLIC include PRIVATE "${KIT_DIR}")
if(NOT EMSCRIPTEN)   # the mix's voice threads (src/pool.cpp; under Emscripten the voices run on the calling thread)
  find_package(Threads REQUIRED)
  target_link_libraries(resonant PUBLIC Threads::Threads)
endif()
# no fused multiply-adds: every step IEEE-rounded, so that every build makes the same models (resonant/pmath.hpp)
target_compile_options(resonant PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
if(EMSCRIPTEN)   # (the room runs every sample on the page's audio thread: for speed there too, not for size. 3% of it against 8%)
  set_source_files_properties(src/room.cpp PROPERTIES COMPILE_OPTIONS "-O2;-msimd128")
endif()

# what the runtime costs on top of the kernels (runtime/bench/bench.cpp): native only
if(NOT EMSCRIPTEN)
  add_executable(runtime_bench bench/bench.cpp)
  target_link_libraries(runtime_bench PRIVATE resonant)
  target_compile_options(runtime_bench PRIVATE -Wall -Wextra -Werror)
  if(MINGW)
    target_link_options(runtime_bench PRIVATE -static)   # runs without the toolchain's DLLs on PATH
  endif()
endif()

# the crew's late helper (runtime/test/crew.cpp, run by test/native/test_threads.py): native only. Its own build of
# the crew, with the hook that holds a batch before it is offered (RESONANT_CREW_TEST).
if(NOT EMSCRIPTEN)
  add_executable(crew_test test/crew.cpp src/crew.cpp src/pool.cpp)
  target_include_directories(crew_test PRIVATE include)
  target_compile_definitions(crew_test PRIVATE RESONANT_CREW_TEST)
  target_compile_options(crew_test PRIVATE -Wall -Wextra -Werror)
  if(MINGW)
    target_link_options(crew_test PRIVATE -static)
  endif()
  # a core each for the mix's threads (runtime/test/seats.cpp, run there too)
  add_executable(seats_test test/seats.cpp src/pool.cpp)
  target_include_directories(seats_test PRIVATE include)
  target_compile_options(seats_test PRIVATE -Wall -Wextra -Werror)
  if(MINGW)
    target_link_options(seats_test PRIVATE -static)
  endif()
endif()

# the grid instruments' simulations alone, for test/native/kernels.py
if(NOT EMSCRIPTEN)
  add_library(grid_kernels SHARED test/kernels.cpp src/grid_kernels.cpp $<TARGET_OBJECTS:steps>)
  target_include_directories(grid_kernels PRIVATE include)
  target_compile_options(grid_kernels PRIVATE -Wall -Wextra -Werror)
  set_target_properties(grid_kernels steps PROPERTIES POSITION_INDEPENDENT_CODE ON)
  if(MINGW)
    target_link_options(grid_kernels PRIVATE -static)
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

# the GPU: WebGPU through webgpu.h. Natively Dawn's DLL (DAWN_DIR, from build/dawn.js:
# webgpu_dawn.dll, its import library, include/webgpu/webgpu.h), copied next to what links it; under Emscripten
# the emdawnwebgpu port (EMDAWN_PORT, its .port.py). Without either, the runtime builds without its GPU.
set(DAWN_DIR "" CACHE PATH "Dawn for the native build (build/dawn.js)")
set(EMDAWN_PORT "" CACHE FILEPATH "the emdawnwebgpu port (build/dawn.js)")
if(EMSCRIPTEN AND EMDAWN_PORT)
  add_library(webgpu INTERFACE)
  target_compile_options(webgpu INTERFACE "--use-port=${EMDAWN_PORT}")
  target_link_options(webgpu INTERFACE "--use-port=${EMDAWN_PORT}")
  set(RESONANT_GPU ON)
elseif(NOT EMSCRIPTEN AND DAWN_DIR)
  add_library(webgpu SHARED IMPORTED)
  set_target_properties(webgpu PROPERTIES IMPORTED_LOCATION "${DAWN_DIR}/webgpu_dawn.dll"
    IMPORTED_IMPLIB "${DAWN_DIR}/webgpu_dawn.lib" INTERFACE_INCLUDE_DIRECTORIES "${DAWN_DIR}/include")
  set(RESONANT_GPU ON)
else()
  set(RESONANT_GPU OFF)
endif()
message(STATUS "resonant: GPU ${RESONANT_GPU}")

if(RESONANT_GPU)
  # the GPU host (runtime/src/gpu.cpp), on top of the runtime
  add_library(resonant_gpu STATIC src/gpu.cpp src/gpu_voices.cpp)
  target_link_libraries(resonant_gpu PUBLIC resonant webgpu)
  target_compile_options(resonant_gpu PRIVATE -Wall -Wextra -Werror -ffp-contract=off)

  add_executable(gpu_probe tools/gpu_probe.cpp)
  target_link_libraries(gpu_probe PRIVATE webgpu)
  target_compile_options(gpu_probe PRIVATE -Wall -Wextra -Werror)
  if(EMSCRIPTEN)
    set_target_properties(gpu_probe PROPERTIES SUFFIX ".mjs" RUNTIME_OUTPUT_DIRECTORY "${KIT_DIR}/runtime")
    target_link_options(gpu_probe PRIVATE -sEXPORT_ES6 -sENVIRONMENT=node)
  else()
    if(MINGW)
      target_link_options(gpu_probe PRIVATE -static)   # all but Dawn's DLL, which sits beside it
    endif()
    add_custom_command(TARGET gpu_probe POST_BUILD COMMAND ${CMAKE_COMMAND} -E copy_if_different
      "${DAWN_DIR}/webgpu_dawn.dll" "$<TARGET_FILE_DIR:gpu_probe>")
    # the renderer's backend gpu (runtime/tools/render.cpp)
    target_link_libraries(resonant-render PRIVATE resonant_gpu)
    target_compile_definitions(resonant-render PRIVATE RESONANT_GPU)
    # the host natively: every instrument in the kit, struck (test/native/test_gpu.py)
    add_executable(gpu_smoke test/gpu_smoke.cpp)
    target_link_libraries(gpu_smoke PRIVATE resonant_gpu)
    target_compile_options(gpu_smoke PRIVATE -Wall -Wextra -Werror)
    if(MINGW)
      target_link_options(gpu_smoke PRIVATE -static)
    endif()
  endif()
endif()

# the Python module: resonant._resonant beside python/resonant/__init__.py, natively, when the
# Python given (Python_EXECUTABLE: build/runtime.js passes the project's .venv; scikit-build-core its own) has nanobind.
# In the build it lands in build-native/python/resonant; `uv pip install ./python` installs it (python/pyproject.toml).
if(NOT EMSCRIPTEN)
  option(RESONANT_PYTHON "build the Python module, if nanobind is there" ON)
  set(RESONANT_PYTHON_BUILT OFF)
  if(RESONANT_PYTHON)
    find_package(Python 3.10 COMPONENTS Interpreter Development.Module OPTIONAL_COMPONENTS Development.SABIModule)
    if(Python_FOUND)
      execute_process(COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir OUTPUT_STRIP_TRAILING_WHITESPACE
        OUTPUT_VARIABLE nanobind_ROOT RESULT_VARIABLE NANOBIND_MISSING ERROR_QUIET)
    endif()
    if(Python_FOUND AND NOT NANOBIND_MISSING)
      find_package(nanobind CONFIG REQUIRED)
      set(PY_OUT "${CMAKE_BINARY_DIR}/python/resonant")
      set(PY_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/../python/resonant/__init__.py" "${CMAKE_CURRENT_SOURCE_DIR}/../python/resonant/cli.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/../python/resonant/__main__.py" "${CMAKE_CURRENT_SOURCE_DIR}/../python/resonant/picture.py" "${CMAKE_CURRENT_SOURCE_DIR}/../python/resonant/compare.py" "${CMAKE_CURRENT_SOURCE_DIR}/../python/resonant/beats.py" "${CMAKE_CURRENT_SOURCE_DIR}/../python/resonant/songs.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/../python/resonant/py.typed")
      # in a wheel, Python's stable ABI: one for every Python from 3.12 (python/pyproject.toml wheel.py-api; before
      # that nanobind builds for the one Python)
      if(SKBUILD)
        nanobind_add_module(_resonant STABLE_ABI NB_STATIC python/module.cpp)
      else()
        nanobind_add_module(_resonant NB_STATIC python/module.cpp)
      endif()
      if(KIT_ARCH STREQUAL "x86-64-v3")   # the kernels need such a CPU: importing on another says so (module.cpp)
        target_compile_definitions(_resonant PRIVATE RESONANT_X86_64_V3)
      endif()
      target_link_libraries(_resonant PRIVATE resonant)
      # on Linux and macOS a shared module takes only position-independent code: the engine's libraries it links in too
      set_target_properties(resonant steps PROPERTIES POSITION_INDEPENDENT_CODE ON)
      if(TARGET resonant_gpu)
        set_target_properties(resonant_gpu PROPERTIES POSITION_INDEPENDENT_CODE ON)
      endif()
      set_target_properties(_resonant PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${PY_OUT}" RUNTIME_OUTPUT_DIRECTORY "${PY_OUT}")
      if(MINGW)
        target_link_options(_resonant PRIVATE -static)   # only Python's DLL, the C runtime's and Dawn's
      endif()
      # the package's Python files beside it, copied again whenever one changes (not only when the module relinks)
      file(GLOB PY_LIBRARY CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/../python/resonant/library/*.txt")   # songs.py's
      set(PY_COPIED "")
      foreach(src ${PY_LIBRARY})
        get_filename_component(name "${src}" NAME)
        add_custom_command(OUTPUT "${PY_OUT}/library/${name}" COMMAND ${CMAKE_COMMAND} -E make_directory "${PY_OUT}/library"
          COMMAND ${CMAKE_COMMAND} -E copy_if_different "${src}" "${PY_OUT}/library/${name}" DEPENDS "${src}")
        list(APPEND PY_COPIED "${PY_OUT}/library/${name}")
      endforeach()
      foreach(src ${PY_SOURCES})
        get_filename_component(name "${src}" NAME)
        add_custom_command(OUTPUT "${PY_OUT}/${name}" COMMAND ${CMAKE_COMMAND} -E copy_if_different "${src}" "${PY_OUT}/${name}"
          DEPENDS "${src}")
        list(APPEND PY_COPIED "${PY_OUT}/${name}")
      endforeach()
      add_custom_target(resonant_py ALL DEPENDS ${PY_COPIED})
      if(RESONANT_GPU)
        target_link_libraries(_resonant PRIVATE resonant_gpu)
        target_compile_definitions(_resonant PRIVATE RESONANT_GPU)
        add_custom_command(TARGET _resonant POST_BUILD COMMAND ${CMAKE_COMMAND} -E copy_if_different
          "${DAWN_DIR}/webgpu_dawn.dll" "${PY_OUT}")
      endif()
      if(SKBUILD)
        install(TARGETS _resonant LIBRARY DESTINATION resonant RUNTIME DESTINATION resonant)
        # the licenses of what is in the wheel: ours, and nanobind's (linked in), which its package keeps in its metadata
        install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/../LICENSE" DESTINATION "${SKBUILD_METADATA_DIR}/licenses")
        file(TO_CMAKE_PATH "${nanobind_ROOT}" NANOBIND_DIR)
        file(GLOB NANOBIND_LICENSE "${NANOBIND_DIR}/../../nanobind-*.dist-info/licenses/LICENSE")
        if(NOT NANOBIND_LICENSE)
          message(FATAL_ERROR "nanobind's LICENSE isn't where its package keeps it: a wheel must carry it")
        endif()
        install(FILES ${NANOBIND_LICENSE} DESTINATION "${SKBUILD_METADATA_DIR}/licenses" RENAME LICENSE.nanobind)
        if(RESONANT_GPU)
          install(FILES "${DAWN_DIR}/webgpu_dawn.dll" DESTINATION resonant)
        endif()
      endif()
      set(RESONANT_PYTHON_BUILT ON)
    endif()
  endif()
  message(STATUS "resonant: Python module ${RESONANT_PYTHON_BUILT}")
endif()

# the differential tests' entry points (test/runtime): an ES module for Node
if(EMSCRIPTEN)
  add_executable(runtime_test test/api.cpp)
  target_link_libraries(runtime_test PRIVATE resonant)
  if(RESONANT_GPU)   # the GPU host's entry points (test/runtime/gpu.test.js)
    target_link_libraries(runtime_test PRIVATE resonant_gpu)
    target_compile_definitions(runtime_test PRIVATE RESONANT_GPU)
  endif()
  target_compile_options(runtime_test PRIVATE -Wall -Wextra -Werror)
  set_target_properties(runtime_test PROPERTIES SUFFIX ".mjs" RUNTIME_OUTPUT_DIRECTORY "${KIT_DIR}/runtime")
  target_link_options(runtime_test PRIVATE -sMODULARIZE -sEXPORT_ES6 -sENVIRONMENT=node -sALLOW_MEMORY_GROWTH -sSTACK_SIZE=1MB
    "-sEXPORTED_FUNCTIONS=_malloc,_free" -sEXPORTED_RUNTIME_METHODS=HEAPU8,HEAPF32,HEAPF64,HEAPU32,UTF8ToString,stringToNewUTF8)
endif()

# the engine for the page's threads (runtime/engine/engine.cpp): the audio worklet's mix, the
# voice threads' sims. Standalone WebAssembly (no Emscripten JavaScript: src/engine/host.js gives
# it the few imports it has), CPU only, built for size; the kernels as the page's (-O3).
if(EMSCRIPTEN)
  add_library(resonant_small STATIC ${RESONANT_SOURCES})
  target_include_directories(resonant_small PUBLIC include PRIVATE "${KIT_DIR}")
  target_compile_options(resonant_small PUBLIC -Oz -fwasm-exceptions PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  add_executable(engine engine/engine.cpp $<TARGET_OBJECTS:steps>)
  target_link_libraries(engine PRIVATE resonant_small)
  target_compile_options(engine PRIVATE -Wall -Wextra -Werror)
  set_target_properties(engine PROPERTIES SUFFIX ".wasm" RUNTIME_OUTPUT_DIRECTORY "${KIT_DIR}/runtime")
  target_link_options(engine PRIVATE -Oz -fwasm-exceptions -sSTANDALONE_WASM --no-entry -sALLOW_MEMORY_GROWTH
    -sINITIAL_MEMORY=16MB -sSTACK_SIZE=1MB)
endif()

# the engine for the page itself (runtime/engine/page.cpp): the session and the GPU's voices, with Emscripten's
# JavaScript (emdawnwebgpu's WebGPU), the WebAssembly inside it, for the page's bundle
if(EMSCRIPTEN)
  add_executable(engine_page engine/page.cpp $<TARGET_OBJECTS:steps>)
  target_link_libraries(engine_page PRIVATE resonant_small)
  if(RESONANT_GPU)
    add_library(resonant_gpu_small STATIC src/gpu.cpp src/gpu_voices.cpp)
    target_link_libraries(resonant_gpu_small PUBLIC resonant_small webgpu)
    target_compile_options(resonant_gpu_small PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
    target_link_libraries(engine_page PRIVATE resonant_gpu_small)
    target_compile_definitions(engine_page PRIVATE RESONANT_GPU)
  endif()
  target_compile_options(engine_page PRIVATE -Wall -Wextra -Werror)
  set_target_properties(engine_page PROPERTIES OUTPUT_NAME "engine-page" SUFFIX ".mjs" RUNTIME_OUTPUT_DIRECTORY "${KIT_DIR}/runtime")
  target_link_options(engine_page PRIVATE -Oz -fwasm-exceptions -sMODULARIZE -sEXPORT_ES6 -sSINGLE_FILE
    -sENVIRONMENT=web,worker,node -sALLOW_MEMORY_GROWTH "-sEXPORTED_FUNCTIONS=_malloc,_free"
    -sEXPORTED_RUNTIME_METHODS=HEAPU8,HEAPF32,UTF8ToString,stringToNewUTF8)
endif()