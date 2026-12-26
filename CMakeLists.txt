cmake_minimum_required(VERSION 3.21)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS VERSION)
file(STRINGS VERSION NM9_VERSION LIMIT_COUNT 1)
project(nm9 VERSION ${NM9_VERSION} LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

if(WIN32)
  add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN _WIN32_WINNT=0x0A00)
  if(MSVC)
    add_compile_options(/utf-8)
  endif()
endif()

find_package(Threads REQUIRED)
find_package(nlohmann_json 3.10 QUIET)
if(NOT nlohmann_json_FOUND)
  set(json_header "${CMAKE_BINARY_DIR}/include/nlohmann/json.hpp")
  file(DOWNLOAD
       "https://raw.githubusercontent.com/nlohmann/json/v3.11.3/single_include/nlohmann/json.hpp"
       "${json_header}"
       EXPECTED_HASH SHA256=9bea4c8066ef4a1c206b2be5a36302f8926f7fdc6087af5d20b417d0cf103ea6
       TLS_VERIFY ON)
  include_directories(SYSTEM "${CMAKE_BINARY_DIR}/include")
else()
  link_libraries(nlohmann_json::nlohmann_json)
endif()

add_library(core
  src/backend/backend_factory.cpp
  src/backend/cpu_backend.cpp
  src/format/crc.cpp
  src/format/matroska.cpp
  src/format/packets.cpp
  src/model/model.cpp
  src/model/weights.cpp
)
target_include_directories(core PUBLIC src)
target_link_libraries(core PRIVATE Threads::Threads)

if(APPLE)
  enable_language(OBJCXX)
  set(CMAKE_OBJCXX_STANDARD 17)
  target_compile_definitions(core PRIVATE ACCELERATE_NEW_LAPACK)
  file(READ src/backend/metal_kernels.metal METAL_KERNELS)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS src/backend/metal_kernels.metal)
  configure_file(src/backend/shader.in metal_source.h @ONLY)
  target_include_directories(core PRIVATE "${CMAKE_BINARY_DIR}")
  target_sources(core PRIVATE src/backend/metal_backend.mm)
  set_source_files_properties(src/backend/metal_backend.mm PROPERTIES COMPILE_FLAGS "-fobjc-arc")
  target_link_libraries(core PRIVATE
    "-framework Accelerate"
    "-framework Foundation"
    "-framework Metal"
    "-framework MetalPerformanceShaders"
  )
elseif(WIN32)
  target_link_libraries(core PRIVATE bcrypt)
  find_package(OpenMP)
  if(OpenMP_CXX_FOUND)
    target_link_libraries(core PRIVATE OpenMP::OpenMP_CXX)
  endif()
else()
  find_package(OpenSSL REQUIRED)
  find_package(OpenMP)
  target_link_libraries(core PRIVATE OpenSSL::Crypto ${CMAKE_DL_LIBS})
  if(OpenMP_CXX_FOUND)
    target_link_libraries(core PRIVATE OpenMP::OpenMP_CXX)
  endif()
  option(NM9_CUDA "Build CUDA plugin if nvcc is available" ON)
  if(NM9_CUDA)
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
      enable_language(CUDA)
      find_package(CUDAToolkit REQUIRED)
      add_library(nm9_cuda MODULE src/backend/cuda_backend.cu)
      set_target_properties(nm9_cuda PROPERTIES CUDA_STANDARD 17)
      target_include_directories(nm9_cuda PRIVATE src)
      target_link_libraries(nm9_cuda PRIVATE CUDA::cublas)
    endif()
  endif()
endif()

add_executable(nm9
  src/cli/main.cpp
  src/cli/media.cpp
  src/cli/model_cache.cpp
  src/cli/options.cpp
  src/cli/pipeline.cpp
  src/cli/progress.cpp
)
target_compile_definitions(nm9 PRIVATE NM9_VERSION="${PROJECT_VERSION}")
if(WIN32)
  target_sources(nm9 PRIVATE src/platform/windows.cpp)
  if(MINGW)
    target_link_options(nm9 PRIVATE -municode)
  endif()
else()
  target_sources(nm9 PRIVATE src/platform/posix.cpp)
endif()
target_link_libraries(nm9 PRIVATE core)
if(TARGET nm9_cuda)
  add_dependencies(nm9 nm9_cuda)
endif()

include(CTest)
if(BUILD_TESTING)
  add_executable(bench tests/bench.cpp)
  target_link_libraries(bench PRIVATE core)
  add_executable(check_format tests/format.cpp)
  target_link_libraries(check_format PRIVATE core)
  add_test(NAME format COMMAND check_format)

  set(NM9_TEST_MODEL "" CACHE FILEPATH "SafeTensors model for the optional integration tests")
  option(NM9_TEST_GPU "Require GPU in the multi-tile regression test" OFF)
  if(NM9_TEST_MODEL)
    add_test(NAME roundtrip COMMAND sh "${CMAKE_CURRENT_SOURCE_DIR}/tests/smoke.sh"
        $<TARGET_FILE:nm9> "${NM9_TEST_MODEL}")
    file(SIZE "${NM9_TEST_MODEL}" NM9_TEST_MODEL_SIZE)
    if(NM9_TEST_MODEL_SIZE EQUAL 119978474)
      add_test(NAME model_cache COMMAND sh "${CMAKE_CURRENT_SOURCE_DIR}/tests/cache.sh"
          $<TARGET_FILE:nm9> "${NM9_TEST_MODEL}")
    endif()
    if(NM9_TEST_GPU)
      add_executable(check_tiles tests/tiles.cpp)
      target_link_libraries(check_tiles PRIVATE core)
      if(TARGET nm9_cuda)
        add_dependencies(check_tiles nm9_cuda)
      endif()
      add_test(NAME gpu_tiles COMMAND check_tiles "${NM9_TEST_MODEL}")
    endif()
  endif()
endif()

install(TARGETS nm9 RUNTIME DESTINATION .)
if(TARGET nm9_cuda)
  install(TARGETS nm9_cuda LIBRARY DESTINATION .)
endif()
install(FILES README.md LICENSE FORMAT.md DESTINATION .)
install(DIRECTORY notices DESTINATION .)
