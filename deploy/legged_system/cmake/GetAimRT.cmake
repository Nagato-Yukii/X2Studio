include(FetchContent)

message(STATUS "Resolving AimRT v1.4.0 ...")

set(aimrt_DOWNLOAD_URL
    "https://github.com/AimRT/AimRT/archive/refs/tags/v1.4.0.tar.gz"
    CACHE STRING "AimRT source archive URL")

if(NOT aimrt_LOCAL_SOURCE AND DEFINED ENV{AIMRT_LOCAL_SOURCE} AND NOT "$ENV{AIMRT_LOCAL_SOURCE}" STREQUAL "")
  set(aimrt_LOCAL_SOURCE "$ENV{AIMRT_LOCAL_SOURCE}" CACHE PATH "Local AimRT source directory")
endif()

if(aimrt_LOCAL_SOURCE)
  message(STATUS "Using local AimRT source: ${aimrt_LOCAL_SOURCE}")
  FetchContent_Declare(
    aimrt
    SOURCE_DIR ${aimrt_LOCAL_SOURCE}
    OVERRIDE_FIND_PACKAGE)
else()
  FetchContent_Declare(
    aimrt
    URL ${aimrt_DOWNLOAD_URL}
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    OVERRIDE_FIND_PACKAGE)
endif()

function(get_aimrt)
  FetchContent_GetProperties(aimrt)
  if(NOT aimrt_POPULATED)
    set(AIMRT_BUILD_RUNTIME ON)
    set(AIMRT_BUILD_WITH_ROS2 ON)
    set(AIMRT_BUILD_ROS2_PLUGIN ON)
    set(AIMRT_BUILD_ICEORYX_PLUGIN OFF)

    set(CMAKE_POLICY_VERSION_MINIMUM
        3.5
        CACHE STRING "Minimum CMake policy version" FORCE)
    set(YAML_CPP_BUILD_TESTS
        OFF
        CACHE BOOL "Disable yaml-cpp tests" FORCE)
    FetchContent_MakeAvailable(aimrt)
  endif()
endfunction()

get_aimrt()
