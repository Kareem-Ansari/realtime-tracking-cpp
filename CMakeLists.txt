cmake_minimum_required(VERSION 3.16)
project(realtime_tracking CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)  # timings are meaningless without optimisation
endif()
add_compile_options(-Wall -Wextra)

# -DSANITIZE_THREAD=ON builds with ThreadSanitizer, which reports data races at run time.
option(SANITIZE_THREAD "Build with ThreadSanitizer" OFF)
if(SANITIZE_THREAD)
  add_compile_options(-fsanitize=thread -g -O1)
  add_link_options(-fsanitize=thread)
endif()

find_package(Threads REQUIRED)
find_package(Eigen3 REQUIRED NO_MODULE)

# The queue and the tracker need neither OpenCV nor ONNX Runtime, so their
# tests build on their own (used for the ThreadSanitizer run in CI).
add_library(tracking STATIC src/box.cpp src/kalman.cpp src/hungarian.cpp src/tracker.cpp)
target_include_directories(tracking PUBLIC include)
target_link_libraries(tracking PUBLIC Eigen3::Eigen)

enable_testing()
add_executable(test_queue tests/test_queue.cpp)
target_include_directories(test_queue PRIVATE include)
target_link_libraries(test_queue PRIVATE Threads::Threads)
add_test(NAME queue COMMAND test_queue)

option(BUILD_PIPELINE "Build the pipeline (needs OpenCV and ONNX Runtime)" ON)
if(BUILD_PIPELINE)
  find_package(OpenCV REQUIRED COMPONENTS core imgproc videoio highgui)
  set(ONNXRUNTIME_ROOT "${CMAKE_SOURCE_DIR}/third_party/onnxruntime" CACHE PATH "Unpacked ONNX Runtime release")
  find_path(ORT_INCLUDE onnxruntime_cxx_api.h
            PATHS "${ONNXRUNTIME_ROOT}/include" "${ONNXRUNTIME_ROOT}/include/onnxruntime" NO_DEFAULT_PATH)
  find_library(ORT_LIB onnxruntime PATHS "${ONNXRUNTIME_ROOT}/lib" NO_DEFAULT_PATH)
  if(NOT ORT_INCLUDE OR NOT ORT_LIB)
    message(FATAL_ERROR "ONNX Runtime not found in ${ONNXRUNTIME_ROOT}. Run scripts/get_onnxruntime.sh first.")
  endif()
  set(CMAKE_BUILD_RPATH "${ONNXRUNTIME_ROOT}/lib")

  add_library(detection STATIC src/detector.cpp)
  target_include_directories(detection PUBLIC include ${ORT_INCLUDE} ${OpenCV_INCLUDE_DIRS})
  target_link_libraries(detection PUBLIC ${ORT_LIB} ${OpenCV_LIBS})

  add_executable(rt_track src/main.cpp)
  target_link_libraries(rt_track PRIVATE detection tracking Threads::Threads)

  add_executable(test_detector tests/test_detector.cpp)
  target_link_libraries(test_detector PRIVATE detection)
  add_test(NAME detector COMMAND test_detector)
endif()
