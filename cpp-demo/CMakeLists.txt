cmake_minimum_required(VERSION 3.21)
project(mss_openvino_fftw_fast LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(MSVC)
  add_compile_options(/O2 /fp:fast /DNOMINMAX /D_CRT_SECURE_NO_WARNINGS)
else()
  add_compile_options(-O3 -ffast-math)
endif()

set(FFTW_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/fftw-3.3.5-dll64")
set(FFTW_INCLUDE_DIR "${FFTW_ROOT}")
set(FFTW_LIB_FILE "${FFTW_ROOT}/libfftw3f-3.lib")
set(FFTW_DLL_FILE "${FFTW_ROOT}/libfftw3f-3.dll")

if(NOT EXISTS "${FFTW_INCLUDE_DIR}/fftw3.h")
  message(FATAL_ERROR "FFTW header not found: ${FFTW_INCLUDE_DIR}/fftw3.h")
endif()
if(NOT EXISTS "${FFTW_LIB_FILE}")
  message(FATAL_ERROR "FFTW import lib not found: ${FFTW_LIB_FILE}")
endif()

find_package(OpenVINO REQUIRED COMPONENTS Runtime)

add_executable(mss_openvino_fast
  src/main.cpp
)

target_include_directories(mss_openvino_fast PRIVATE "${FFTW_INCLUDE_DIR}")
target_link_libraries(mss_openvino_fast PRIVATE "${FFTW_LIB_FILE}")

if(TARGET openvino::runtime)
  target_link_libraries(mss_openvino_fast PRIVATE openvino::runtime)
elseif(TARGET OpenVINO::runtime)
  target_link_libraries(mss_openvino_fast PRIVATE OpenVINO::runtime)
else()
  message(FATAL_ERROR "OpenVINO runtime target not found")
endif()

if(WIN32)
  add_custom_command(TARGET mss_openvino_fast POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
            $<TARGET_RUNTIME_DLLS:mss_openvino_fast>
            $<TARGET_FILE_DIR:mss_openvino_fast>
    COMMAND_EXPAND_LISTS
    COMMENT "Copy runtime DLL dependencies next to executable"
  )
endif()

if(EXISTS "${FFTW_DLL_FILE}")
  add_custom_command(TARGET mss_openvino_fast POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${FFTW_DLL_FILE}"
            "$<TARGET_FILE_DIR:mss_openvino_fast>"
    COMMENT "Ensure FFTW DLL exists next to executable"
  )
endif()

set(OV_RUNTIME_TARGET "")
if(TARGET openvino::runtime)
  set(OV_RUNTIME_TARGET openvino::runtime)
elseif(TARGET OpenVINO::runtime)
  set(OV_RUNTIME_TARGET OpenVINO::runtime)
endif()

set(DEFAULT_MODEL_XML "${CMAKE_CURRENT_SOURCE_DIR}/../models/model_bs_roformer_ep_368_sdr_12.9628_fp16.xml")
set(DEFAULT_MODEL_BIN "${CMAKE_CURRENT_SOURCE_DIR}/../models/model_bs_roformer_ep_368_sdr_12.9628_fp16.bin")
set(DEFAULT_TEST_WAV "${CMAKE_CURRENT_SOURCE_DIR}/../input/wavs/test.wav")
set(DEFAULT_RUN_BAT "${CMAKE_CURRENT_SOURCE_DIR}/run_infer.bat")

set(RUNTIME_ASSETS "")
if(EXISTS "${DEFAULT_MODEL_XML}")
  list(APPEND RUNTIME_ASSETS "${DEFAULT_MODEL_XML}")
endif()
if(EXISTS "${DEFAULT_MODEL_BIN}")
  list(APPEND RUNTIME_ASSETS "${DEFAULT_MODEL_BIN}")
endif()
if(EXISTS "${DEFAULT_TEST_WAV}")
  list(APPEND RUNTIME_ASSETS "${DEFAULT_TEST_WAV}")
endif()

if(RUNTIME_ASSETS)
  add_custom_command(TARGET mss_openvino_fast POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
            ${RUNTIME_ASSETS}
            "$<TARGET_FILE_DIR:mss_openvino_fast>"
    COMMAND_EXPAND_LISTS
    COMMENT "Copy default model and test wav next to executable"
  )
endif()

if(EXISTS "${DEFAULT_RUN_BAT}")
  add_custom_command(TARGET mss_openvino_fast POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${DEFAULT_RUN_BAT}"
            "$<TARGET_FILE_DIR:mss_openvino_fast>"
    COMMENT "Copy run_infer.bat next to executable"
  )
endif()

if(OV_RUNTIME_TARGET)
  get_target_property(OV_IMPORTED_DLL "${OV_RUNTIME_TARGET}" IMPORTED_LOCATION_RELEASE)
  if(NOT OV_IMPORTED_DLL)
    get_target_property(OV_IMPORTED_DLL "${OV_RUNTIME_TARGET}" IMPORTED_LOCATION)
  endif()

  if(OV_IMPORTED_DLL)
    get_filename_component(OV_DLL_DIR "${OV_IMPORTED_DLL}" DIRECTORY)
    file(GLOB OV_ALL_DLLS "${OV_DLL_DIR}/*.dll")
    if(OV_ALL_DLLS)
      add_custom_command(TARGET mss_openvino_fast POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
                ${OV_ALL_DLLS}
                "$<TARGET_FILE_DIR:mss_openvino_fast>"
        COMMAND_EXPAND_LISTS
        COMMENT "Copy all OpenVINO plugin/runtime DLLs next to executable"
      )
    endif()
  endif()
endif()
