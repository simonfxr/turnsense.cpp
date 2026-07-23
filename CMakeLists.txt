cmake_minimum_required(VERSION 3.18)
project(turnsense VERSION 1.1.0 LANGUAGES C CXX)

include(GNUInstallDirs)
set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(APPLE)
    set(_TURNSENSE_DEFAULT_VULKAN OFF)
    set(_TURNSENSE_DEFAULT_METAL ON)
else()
    set(_TURNSENSE_DEFAULT_VULKAN ON)
    set(_TURNSENSE_DEFAULT_METAL OFF)
endif()
option(TURNSENSE_VULKAN "Enable Vulkan GPU backend" ${_TURNSENSE_DEFAULT_VULKAN})
option(TURNSENSE_METAL "Enable Metal GPU backend" ${_TURNSENSE_DEFAULT_METAL})
option(TURNSENSE_CUDA "Enable CUDA GPU backend" OFF)
option(TURNSENSE_INSTALL "Generate install targets" ON)
option(TURNSENSE_BUILD_CLI "Build CLI tool" ON)
option(TURNSENSE_BUILD_QUANTIZER "Build native GGUF quantizer" ON)
option(TURNSENSE_BUILD_TESTS "Build tests" ON)
option(TURNSENSE_WERROR "Treat warnings in TurnSense sources as errors" OFF)
set(TURNSENSE_MODEL_PATH "" CACHE FILEPATH "GGUF model used by tests")
set(TURNSENSE_QUANTIZED_MODEL_PATH "" CACHE FILEPATH "Q8_0 GGUF model used by parity tests")
if(TURNSENSE_QUANTIZED_MODEL_PATH AND NOT TURNSENSE_MODEL_PATH)
    message(FATAL_ERROR "TURNSENSE_QUANTIZED_MODEL_PATH requires TURNSENSE_MODEL_PATH")
endif()

set(_TURNSENSE_SAVED_BSL ${BUILD_SHARED_LIBS})
set(BUILD_SHARED_LIBS OFF)
if(NOT TARGET ggml)
set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GGML_CPU ON CACHE BOOL "" FORCE)
set(GGML_OPENMP ON CACHE BOOL "" FORCE)
set(GGML_VULKAN ${TURNSENSE_VULKAN} CACHE BOOL "" FORCE)
set(GGML_METAL ${TURNSENSE_METAL} CACHE BOOL "" FORCE)
set(GGML_METAL_EMBED_LIBRARY ${TURNSENSE_METAL} CACHE BOOL "" FORCE)
set(GGML_CUDA ${TURNSENSE_CUDA} CACHE BOOL "" FORCE)
set(GGML_SYCL OFF CACHE BOOL "" FORCE)
set(GGML_BLAS OFF CACHE BOOL "" FORCE)
set(GGML_CANN OFF CACHE BOOL "" FORCE)
set(GGML_RPC OFF CACHE BOOL "" FORCE)
set(GGML_NATIVE ON CACHE BOOL "" FORCE)
if(_TURNSENSE_SAVED_BSL)
    add_subdirectory(ggml EXCLUDE_FROM_ALL)
else()
    add_subdirectory(ggml)
endif()
else()
    message(STATUS "TurnSense: using parent-provided ggml target")
endif()
set(BUILD_SHARED_LIBS ${_TURNSENSE_SAVED_BSL})

if(TURNSENSE_VULKAN AND TARGET ggml-vulkan)
    set(TURNSENSE_HAS_VULKAN TRUE)
    message(STATUS "TurnSense Vulkan backend: enabled")
else()
    set(TURNSENSE_HAS_VULKAN FALSE)
endif()
if(TURNSENSE_METAL AND TARGET ggml-metal)
    set(TURNSENSE_HAS_METAL TRUE)
    message(STATUS "TurnSense Metal backend: enabled")
else()
    set(TURNSENSE_HAS_METAL FALSE)
endif()
if(TURNSENSE_CUDA AND TARGET ggml-cuda)
    set(TURNSENSE_HAS_CUDA TRUE)
    message(STATUS "TurnSense CUDA backend: enabled")
else()
    set(TURNSENSE_HAS_CUDA FALSE)
endif()

add_library(turnsense
    src/turnsense.cpp
    src/tokenizer.cpp
    src/unicode.cpp)
target_include_directories(turnsense
    PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
           $<INSTALL_INTERFACE:include>
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(turnsense PRIVATE ggml)
set_property(TARGET turnsense PROPERTY INTERFACE_LINK_LIBRARIES
    "$<BUILD_INTERFACE:$<LINK_ONLY:ggml>>;$<INSTALL_INTERFACE:$<LINK_ONLY:ggml::ggml>>")
target_compile_definitions(turnsense PRIVATE TURNSENSE_BUILD _GNU_SOURCE)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(turnsense PRIVATE -Wall -Wextra -Wpedantic)
    if(TURNSENSE_WERROR)
        target_compile_options(turnsense PRIVATE -Werror)
    endif()
endif()
if(TURNSENSE_HAS_VULKAN)
    target_compile_definitions(turnsense PRIVATE TURNSENSE_HAS_VULKAN)
endif()
if(TURNSENSE_HAS_METAL)
    target_compile_definitions(turnsense PRIVATE TURNSENSE_HAS_METAL)
endif()
if(TURNSENSE_HAS_CUDA)
    target_compile_definitions(turnsense PRIVATE TURNSENSE_HAS_CUDA)
endif()
set_target_properties(turnsense PROPERTIES
    C_VISIBILITY_PRESET hidden CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON)
if(BUILD_SHARED_LIBS AND UNIX AND NOT APPLE)
    target_link_options(turnsense PRIVATE
        "LINKER:--version-script=${CMAKE_CURRENT_SOURCE_DIR}/cmake/turnsense.map")
endif()
find_package(Threads REQUIRED)
target_link_libraries(turnsense PRIVATE Threads::Threads m)

if(TURNSENSE_BUILD_CLI AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tools/turnsense_cli.c")
    add_executable(turnsense_cli tools/turnsense_cli.c)
    target_link_libraries(turnsense_cli PRIVATE turnsense m)
    if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(turnsense_cli PRIVATE -Wall -Wextra -Wpedantic)
    endif()
endif()

if(TURNSENSE_BUILD_QUANTIZER)
    add_executable(turnsense_quantize tools/turnsense_quantize.cpp)
    target_link_libraries(turnsense_quantize PRIVATE turnsense ggml)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(turnsense_quantize PRIVATE -Wall -Wextra -Wpedantic)
        if(TURNSENSE_WERROR)
            target_compile_options(turnsense_quantize PRIVATE -Werror)
        endif()
    endif()
endif()

if(TURNSENSE_BUILD_TESTS)
    enable_testing()
    add_executable(test_api tests/test_api.c)
    target_link_libraries(test_api PRIVATE turnsense m)
    add_executable(test_parity_helper tests/test_parity_helper.c)
    target_link_libraries(test_parity_helper PRIVATE turnsense m)
    add_executable(test_tokenizer
        tests/test_tokenizer.cpp
        src/tokenizer.cpp
        src/unicode.cpp)
    target_include_directories(test_tokenizer PRIVATE src)
    target_compile_definitions(test_tokenizer PRIVATE
        SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    if(TURNSENSE_MODEL_PATH)
        target_compile_definitions(test_api PRIVATE
            TURNSENSE_MODEL_PATH="${TURNSENSE_MODEL_PATH}")
        find_package(Python3 COMPONENTS Interpreter QUIET)
        if(Python3_Interpreter_FOUND)
            add_test(NAME malformed_model_validation
                COMMAND ${Python3_EXECUTABLE}
                    ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_malformed_models.py
                    $<TARGET_FILE:test_parity_helper>
                    ${TURNSENSE_MODEL_PATH})
            if(TARGET turnsense_quantize)
                add_test(NAME quantizer_validation
                    COMMAND ${Python3_EXECUTABLE}
                        ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_quantizer.py
                        $<TARGET_FILE:turnsense_quantize>
                        $<TARGET_FILE:test_parity_helper>
                        ${TURNSENSE_MODEL_PATH})
                set_tests_properties(quantizer_validation PROPERTIES TIMEOUT 600)
            endif()
            if(TURNSENSE_QUANTIZED_MODEL_PATH)
                add_test(NAME q8_0_cpu_parity
                    COMMAND ${Python3_EXECUTABLE}
                        ${CMAKE_CURRENT_SOURCE_DIR}/validate_parity.py
                        --helper $<TARGET_FILE:test_parity_helper>
                        --fixture ${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/onnx_reference.json
                        --fp32 ${TURNSENSE_MODEL_PATH}
                        --quantized ${TURNSENSE_QUANTIZED_MODEL_PATH})
                set_tests_properties(q8_0_cpu_parity PROPERTIES TIMEOUT 600)
                if(TURNSENSE_HAS_VULKAN)
                    add_test(NAME q8_0_vulkan_parity
                        COMMAND ${Python3_EXECUTABLE}
                            ${CMAKE_CURRENT_SOURCE_DIR}/validate_parity.py
                            --helper $<TARGET_FILE:test_parity_helper>
                            --fixture ${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/onnx_reference.json
                            --fp32 ${TURNSENSE_MODEL_PATH}
                            --fp32-tolerance 1e-3
                            --quantized ${TURNSENSE_QUANTIZED_MODEL_PATH}
                            --vulkan)
                    set_tests_properties(q8_0_vulkan_parity PROPERTIES TIMEOUT 600)
                endif()
                if(TURNSENSE_HAS_CUDA)
                    add_test(NAME q8_0_cuda_parity
                        COMMAND ${Python3_EXECUTABLE}
                            ${CMAKE_CURRENT_SOURCE_DIR}/validate_parity.py
                            --helper $<TARGET_FILE:test_parity_helper>
                            --fixture ${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/onnx_reference.json
                            --fp32 ${TURNSENSE_MODEL_PATH}
                            --fp32-tolerance 1e-3
                            --quantized ${TURNSENSE_QUANTIZED_MODEL_PATH}
                            --cuda)
                    set_tests_properties(q8_0_cuda_parity PROPERTIES TIMEOUT 600)
                endif()
            endif()
        endif()
    endif()
    add_test(NAME api_validation COMMAND test_api)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/models/tokenizer.json")
        add_test(NAME tokenizer_validation COMMAND test_tokenizer)
    else()
        message(STATUS
            "TurnSense tokenizer validation disabled: models/tokenizer.json not provisioned")
    endif()
    if(UNIX)
        add_test(NAME no_onnx_symbols
            COMMAND sh -c "! nm $<TARGET_FILE:turnsense> 2>/dev/null | grep -qi onnx")
    endif()
endif()

if(TURNSENSE_INSTALL)
    install(TARGETS turnsense
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
    install(FILES include/turnsense.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
    if(TARGET turnsense_cli)
        install(TARGETS turnsense_cli RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
    endif()
    if(TARGET turnsense_quantize)
        install(TARGETS turnsense_quantize RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
    endif()
    include(CMakePackageConfigHelpers)
    configure_package_config_file(cmake/turnsense-config.cmake.in
        ${CMAKE_CURRENT_BINARY_DIR}/turnsense-config.cmake
        INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/turnsense
        PATH_VARS CMAKE_INSTALL_INCLUDEDIR CMAKE_INSTALL_LIBDIR)
    write_basic_package_version_file(
        ${CMAKE_CURRENT_BINARY_DIR}/turnsense-config-version.cmake
        VERSION ${PROJECT_VERSION} COMPATIBILITY SameMajorVersion)
    install(FILES ${CMAKE_CURRENT_BINARY_DIR}/turnsense-config.cmake
                  ${CMAKE_CURRENT_BINARY_DIR}/turnsense-config-version.cmake
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/turnsense)
endif()
