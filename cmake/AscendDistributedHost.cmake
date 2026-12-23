# One SDK-linked adapter shared by every Python distributed example.
# Wheels built without a CANN SDK retain the usual stub-only Ascend backend.
set(TILELANG_ASCEND_DISTRIBUTED_HOST "AUTO" CACHE STRING
    "Build the Ascend distributed Host adapter (AUTO, ON or OFF)")
set_property(CACHE TILELANG_ASCEND_DISTRIBUTED_HOST PROPERTY STRINGS AUTO ON OFF)
if(NOT TILELANG_ASCEND_DISTRIBUTED_HOST MATCHES "^(AUTO|ON|OFF)$")
  message(FATAL_ERROR "TILELANG_ASCEND_DISTRIBUTED_HOST must be AUTO, ON or OFF")
endif()
if(TILELANG_ASCEND_DISTRIBUTED_HOST STREQUAL "OFF")
  return()
endif()
set(TILELANG_ASCEND_DISTRIBUTED_SDK "$ENV{ASCEND_HOME_PATH}" CACHE PATH
    "CANN root for the Ascend distributed Host adapter")

function(tilelang_add_ascend_distributed_host)
  set(sdk "${TILELANG_ASCEND_DISTRIBUTED_SDK}")
  set(missing "")
  if(NOT USE_ASCEND OR NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    list(APPEND missing "Ascend enabled on Linux")
  endif()
  if(NOT sdk)
    list(APPEND missing "CANN SDK (source set_env.sh or set TILELANG_ASCEND_DISTRIBUTED_SDK)")
  else()
    foreach(header IN ITEMS acl/acl.h hccl/hccl.h hccl/hccl_comm.h hccl/hccl_rank_graph.h hccl/hccl_res.h)
      if(NOT EXISTS "${sdk}/include/${header}")
        list(APPEND missing "${header}")
      endif()
    endforeach()
    foreach(component IN ITEMS ascendcl hccl hcomm c_sec)
      find_library(sdk_${component} NAMES ${component}
        PATHS "${sdk}/lib64" "${sdk}/lib" NO_DEFAULT_PATH NO_CACHE)
      if(NOT sdk_${component})
        list(APPEND missing "lib${component}")
      endif()
    endforeach()
  endif()
  if(missing)
    if(TILELANG_ASCEND_DISTRIBUTED_HOST STREQUAL "ON")
      message(FATAL_ERROR "Cannot build Ascend distributed Host adapter: ${missing}")
    endif()
    message(STATUS "Skipping Ascend distributed Host adapter: ${missing}")
    return()
  endif()

  set(runtime "${CMAKE_CURRENT_SOURCE_DIR}/tilelang/ascend/distributed")
  add_library(tilelang_ascend_distributed_host SHARED
    "${runtime}/_mesh_native.cpp")
  target_include_directories(tilelang_ascend_distributed_host PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src" "${sdk}/include")
  target_compile_features(tilelang_ascend_distributed_host PRIVATE cxx_std_17)
  target_link_libraries(tilelang_ascend_distributed_host PRIVATE
    "${sdk_ascendcl}" "${sdk_hccl}" "${sdk_hcomm}" "${sdk_c_sec}")
  target_link_options(tilelang_ascend_distributed_host PRIVATE "LINKER:-z,defs")
  set_target_properties(tilelang_ascend_distributed_host PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
    SKIP_BUILD_RPATH TRUE)
  if(EXISTS "${sdk}/asc/include/comm_api/aicore/hcomm/hcomm.h")
    target_compile_definitions(tilelang_ascend_distributed_host PRIVATE TL_ASCEND_COMM_RW=1)
    if(EXISTS "${sdk}/pkg_inc/hcomm/hcomm_res_entity_defs.h")
      target_include_directories(tilelang_ascend_distributed_host PRIVATE "${sdk}/pkg_inc" "${sdk}/include/hcomm")
      target_compile_definitions(tilelang_ascend_distributed_host PRIVATE TL_ASCEND_CTP_ENTITIES=1)
    endif()
  endif()
  # Probe CCU and the optional AICPU KFC fallback independently. An SDK
  # without either launcher can still build the mesh adapter.
  find_library(sdk_runtime NAMES runtime
    PATHS "${sdk}/lib64" "${sdk}/lib" NO_DEFAULT_PATH NO_CACHE)
  if(sdk_runtime)
    include(CheckCXXSourceCompiles)
    set(CMAKE_REQUIRED_INCLUDES "${sdk}/include" "${sdk}/pkg_inc" "${sdk}/asc")
    set(CMAKE_REQUIRED_LIBRARIES "${sdk_runtime}" "${sdk_ascendcl}")
    foreach(launcher IN ITEMS CCU KFC)
      set(feature "TL_HAS_MC2_${launcher}_LAUNCH")
      unset(${feature} CACHE)
      check_cxx_source_compiles("
        #define ${feature}
        #include \"${runtime}/_mc2_native.cpp\"
        int main() { return 0; }
      " ${feature})
      if(${feature})
        target_compile_definitions(tilelang_ascend_distributed_host PRIVATE ${feature})
      endif()
    endforeach()
    if(TL_HAS_MC2_CCU_LAUNCH OR TL_HAS_MC2_KFC_LAUNCH)
      target_sources(tilelang_ascend_distributed_host PRIVATE "${runtime}/_mc2_native.cpp")
      target_include_directories(tilelang_ascend_distributed_host PRIVATE "${sdk}/pkg_inc" "${sdk}/asc")
      target_link_libraries(tilelang_ascend_distributed_host PRIVATE "${sdk_runtime}")
    endif()
  endif()
  install(TARGETS tilelang_ascend_distributed_host LIBRARY DESTINATION tilelang/lib)
endfunction()
tilelang_add_ascend_distributed_host()
