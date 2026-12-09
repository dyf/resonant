# The engine's runtime in C++ (docs/native.md, step 3). Built two ways:
#
#   natively (clang):   cmake -S runtime -B build-native -G Ninja && cmake --build build-native
#   Emscripten:         emcmake cmake -S runtime -B build-wasm -G Ninja && cmake --build build-wasm
#
# (npm run runtime does both.) It needs the compiler's output in ../dist (npm run build): kit_specs.inc and
# kit_geometry.inc now, kit.c when the grid core comes over (module 4).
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

add_library(resonant STATIC src/spec.cpp src/params.cpp src/grid.cpp)
target_include_directories(resonant PUBLIC include PRIVATE "${KIT_DIR}")
# no fused multiply-adds: the runtime computes as JavaScript does, step by IEEE-rounded step (src/lang/geometry.js hypot)
target_compile_options(resonant PRIVATE -Wall -Wextra -Werror -ffp-contract=off)

# the differential tests' entry points (test/runtime): an ES module for Node
if(EMSCRIPTEN)
  add_executable(runtime_test test/api.cpp)
  target_link_libraries(runtime_test PRIVATE resonant)
  target_compile_options(runtime_test PRIVATE -Wall -Wextra -Werror)
  set_target_properties(runtime_test PROPERTIES SUFFIX ".mjs" RUNTIME_OUTPUT_DIRECTORY "${KIT_DIR}/runtime")
  target_link_options(runtime_test PRIVATE -sMODULARIZE -sEXPORT_ES6 -sENVIRONMENT=node -sALLOW_MEMORY_GROWTH
    "-sEXPORTED_FUNCTIONS=_malloc,_free" -sEXPORTED_RUNTIME_METHODS=HEAPU8,HEAPF32,HEAPF64,HEAPU32,UTF8ToString,stringToNewUTF8)
endif()
