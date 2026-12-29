cmake_minimum_required(VERSION 3.16)
project(rl_controllers)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

set(CMAKE_SKIP_BUILD_RPATH FALSE)
set(CMAKE_BUILD_WITH_INSTALL_RPATH FALSE)
set(CMAKE_INSTALL_RPATH_USE_LINK_PATH TRUE)
set(CMAKE_INSTALL_RPATH "${CMAKE_INSTALL_PREFIX}/lib")

set(CONTROLLER_INCLUDE_DEPENDS
    pluginlib
    rcpputils
    controller_interface
    realtime_tools
    urdf
    std_msgs
    sensor_msgs
    tf2_ros
)

find_package(ament_cmake REQUIRED)
foreach(Dependency IN ITEMS ${CONTROLLER_INCLUDE_DEPENDS})
  find_package(${Dependency} REQUIRED)
endforeach()

# ── ONNX Runtime (env/arg -> system -> auto-download official GitHub release) ─
set(ONNXRUNTIME_VERSION "1.19.2" CACHE STRING "ONNX Runtime release version")
if(NOT ONNXRUNTIME_ROOT AND DEFINED ENV{ONNXRUNTIME_ROOT} AND NOT "$ENV{ONNXRUNTIME_ROOT}" STREQUAL "")
  set(ONNXRUNTIME_ROOT "$ENV{ONNXRUNTIME_ROOT}" CACHE PATH "Path to ONNX Runtime root")
endif()

if(ONNXRUNTIME_ROOT AND EXISTS "${ONNXRUNTIME_ROOT}/include/onnxruntime_cxx_api.h")
  message(STATUS "Using ONNX Runtime from ONNXRUNTIME_ROOT: ${ONNXRUNTIME_ROOT}")
else()
  find_package(onnxruntime QUIET)
  if(NOT onnxruntime_FOUND)
    include(FetchContent)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
      set(_ORT_ARCH "aarch64")
    else()
      set(_ORT_ARCH "x64")
    endif()
    set(_ORT_URL "https://github.com/microsoft/onnxruntime/releases/download/v${ONNXRUNTIME_VERSION}/onnxruntime-linux-${_ORT_ARCH}-${ONNXRUNTIME_VERSION}.tgz")
    message(STATUS "Fetching official ONNX Runtime ${_ORT_URL} ...")
    FetchContent_Declare(
      onnxruntime_prebuilt
      URL "${_ORT_URL}"
      DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )
    FetchContent_MakeAvailable(onnxruntime_prebuilt)
    set(ONNXRUNTIME_ROOT "${onnxruntime_prebuilt_SOURCE_DIR}")
  endif()
endif()

if(NOT TARGET onnxruntime::onnxruntime)
  find_library(ONNXRUNTIME_LIB NAMES onnxruntime PATHS "${ONNXRUNTIME_ROOT}/lib" NO_DEFAULT_PATH REQUIRED)
  add_library(onnxruntime::onnxruntime SHARED IMPORTED)
  set_target_properties(onnxruntime::onnxruntime PROPERTIES
    IMPORTED_LOCATION "${ONNXRUNTIME_LIB}"
    INTERFACE_INCLUDE_DIRECTORIES "${ONNXRUNTIME_ROOT}/include"
  )
endif()

add_library(
  rl_controllers
  SHARED
  src/RLControllerBase.cpp
  src/PolicyStateBase.cpp
  src/X2Controller.cpp
  src/WalkState.cpp
  src/DreamWaqState.cpp
  src/DuetState.cpp
  src/Utilities.cpp
)

target_compile_features(rl_controllers PUBLIC cxx_std_17)
target_include_directories(rl_controllers PUBLIC
  $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include/rl_controllers>
)

ament_target_dependencies(rl_controllers PUBLIC ${CONTROLLER_INCLUDE_DEPENDS})
target_link_libraries(rl_controllers PRIVATE onnxruntime::onnxruntime)
target_compile_definitions(${PROJECT_NAME} PRIVATE "RL_CONTROLLERS_BUILDING_DLL")

pluginlib_export_plugin_description_file(controller_interface rl_controllers.xml)

install(DIRECTORY config launch DESTINATION share/${PROJECT_NAME})
install(FILES rl_controllers.xml DESTINATION share/${PROJECT_NAME})
install(TARGETS rl_controllers
  EXPORT export_rl_controllers
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)

# Install ONNX Runtime shared libraries alongside rl_controllers so runtime RPATH works out of the box.
if(ONNXRUNTIME_ROOT AND EXISTS "${ONNXRUNTIME_ROOT}/lib")
  file(GLOB _ORT_SO_FILES "${ONNXRUNTIME_ROOT}/lib/libonnxruntime.so*")
  install(FILES ${_ORT_SO_FILES} DESTINATION lib)
endif()

ament_export_targets(export_rl_controllers HAS_LIBRARY_TARGET)
ament_export_dependencies(${CONTROLLER_INCLUDE_DEPENDS})

ament_package()
