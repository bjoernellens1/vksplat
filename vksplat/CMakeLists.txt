cmake_minimum_required(VERSION 3.16)
project(VkSplat)

option(VKSPLAT_BUILD_PYTHON "Build the existing Python extension" ON)
option(VKSPLAT_BUILD_NATIVE_ABI "Build the standalone native session ABI" OFF)
option(VKSPLAT_BUILD_C7B_TRANSPORT_FIXTURE "Build the uninstalled C7b transport fixture" OFF)
set(VKSPLAT_C7B_REGISTERED_CHECKPOINT "" CACHE FILEPATH "Pinned C7b pre-edit NPZ for the uninstalled fixture")
set(VKSPLAT_C7B_REGISTERED_RECEIPT "" CACHE FILEPATH "Pinned C7b typed receipt for the uninstalled fixture")

if(VKSPLAT_C7B_REGISTERED_CHECKPOINT OR VKSPLAT_C7B_REGISTERED_RECEIPT)
    if(NOT VKSPLAT_BUILD_NATIVE_ABI OR NOT VKSPLAT_BUILD_C7B_TRANSPORT_FIXTURE OR
        NOT EXISTS "${VKSPLAT_C7B_REGISTERED_CHECKPOINT}" OR NOT EXISTS "${VKSPLAT_C7B_REGISTERED_RECEIPT}")
        message(FATAL_ERROR "Registered C7b mode requires the uninstalled native fixture, checkpoint, and receipt")
    endif()
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if (MSVC)
    set(CMAKE_CXX_FLAGS "/W4")
    # set(CMAKE_CXX_FLAGS_DEBUG "/Zi /fsanitize=address")
    set(CMAKE_CXX_FLAGS_DEBUG "/Zi")
    set(CMAKE_CXX_FLAGS_RELEASE "/O2")
else()
    set(CMAKE_CXX_FLAGS "-Wall -Wextra")
    # set(CMAKE_CXX_FLAGS_DEBUG "-g -fsanitize=address -fno-omit-frame-pointer -fno-common")
    set(CMAKE_CXX_FLAGS_DEBUG "-g")
    set(CMAKE_CXX_FLAGS_RELEASE "-O3")
endif()

# Find required packages
find_package(Vulkan REQUIRED)
# Find GLM
find_package(glm QUIET)
if(NOT glm_FOUND)
    # If GLM is not found, download it
    message(STATUS "Downloading GLM")
    include(FetchContent)
    FetchContent_Declare(
        glm
        GIT_REPOSITORY https://github.com/g-truc/glm
        GIT_TAG        0.9.9.8
        GIT_SHALLOW    TRUE
    )
    FetchContent_MakeAvailable(glm)
endif()

# Source files
set(SOURCES
    src/buffer.cpp
    src/colmap_reader.cpp
    src/knn.cpp
    src/scheduler.cpp
    src/gs_pipeline.cpp
    src/gs_renderer.cpp
    src/gs_trainer.cpp
    src/gs_training.cpp
    src/perf_timer.cpp
    src/ago/spatial/dirty_tracking.cpp
    src/ago/core/admission_control.cpp
    src/ago/core/scheduler.cpp
    src/ago/runtime/gpu_executor.cpp
)

set(HEADERS
    src/config.h
    src/buffer.h
    src/colmap_reader.h
    src/knn.h
    src/scheduler.h
    src/gs_pipeline.h
    src/gs_renderer.h
    src/gs_trainer.h
    src/gs_training.h
    src/perf_timer.h
    src/shader_inputs.h
    src/ago/core/action_protocol.h
    src/ago/core/mailbox.h
    src/ago/core/admission_control.h
    src/ago/core/scheduler.h
    src/ago/core/rust_control_plane_ffi.h
    src/ago/spatial/dirty_tracking.h
    src/ago/runtime/gpu_executor.h
)

# Keep platform definitions identical for both consumers of the native sources.
if(WIN32)
    set(VKSPLAT_PLATFORM VK_USE_PLATFORM_WIN32_KHR)
elseif(UNIX AND NOT APPLE)
    set(VKSPLAT_PLATFORM VK_USE_PLATFORM_XLIB_KHR)
elseif(APPLE)
    set(VKSPLAT_PLATFORM VK_USE_PLATFORM_MACOS_MVK)
endif()

if(VKSPLAT_BUILD_PYTHON)
    find_package(Python COMPONENTS Interpreter Development REQUIRED)

    # Find pybind11
    find_package(pybind11 QUIET)
    if(NOT pybind11_FOUND)
        # If pybind11 is not found, download it
        message(STATUS "Downloading pybind11")
        include(FetchContent)
        FetchContent_Declare(
            pybind11
            GIT_REPOSITORY https://github.com/pybind/pybind11
            GIT_TAG        v2.11.1
            GIT_SHALLOW    TRUE
        )
        FetchContent_MakeAvailable(pybind11)
    endif()

    # Create the Python module
    pybind11_add_module(vksplat ${SOURCES} ${HEADERS} src/python_bindings.cpp)

    # Link libraries
    target_link_libraries(vksplat PRIVATE
        Vulkan::Vulkan
        glm::glm
        # asan
    )

    # Optional direct link of Rust AGO control plane staticlib (zero Python ctypes overhead)
    set(AGO_RUST_STATICLIB "${CMAKE_CURRENT_SOURCE_DIR}/ago_control_plane/target/release/libago_control_plane.a")
    if(EXISTS "${AGO_RUST_STATICLIB}")
        message(STATUS "Linking Rust AGO control plane staticlib: ${AGO_RUST_STATICLIB}")
        target_compile_definitions(vksplat PRIVATE VKSPLAT_HAS_RUST_CONTROL_PLANE=1)
        if(UNIX AND NOT APPLE)
            target_link_libraries(vksplat PRIVATE "${AGO_RUST_STATICLIB}" pthread dl m)
        else()
            target_link_libraries(vksplat PRIVATE "${AGO_RUST_STATICLIB}")
        endif()
    else()
        message(STATUS "Rust AGO control plane staticlib not found at ${AGO_RUST_STATICLIB}; building C++-only scheduler backend")
    endif()

    # Compiler-specific options
    target_compile_definitions(vksplat PRIVATE VERSION_INFO=${EXAMPLE_VERSION_INFO})

    if(DEFINED OPTIMIZATION_LEVEL)
        target_compile_definitions(vksplat PRIVATE
            "OPTIMIZATION_LEVEL=${OPTIMIZATION_LEVEL}")
    endif()

    # Set properties
    set_target_properties(vksplat PROPERTIES
        CXX_VISIBILITY_PRESET "hidden"
        INTERPROCEDURAL_OPTIMIZATION TRUE
    )
    target_compile_definitions(vksplat PRIVATE ${VKSPLAT_PLATFORM})
    install(TARGETS vksplat DESTINATION .)
endif()

if(VKSPLAT_BUILD_NATIVE_ABI)
    find_package(Threads REQUIRED)
    add_library(vksplat_native_core OBJECT ${SOURCES} ${HEADERS}
        src/native_measured_map_transfer.cpp src/native_measured_slot_transfer.cpp src/native_measured_checkpoint_codec.cpp)
    target_include_directories(vksplat_native_core PRIVATE include)
    target_link_libraries(vksplat_native_core PRIVATE Vulkan::Vulkan glm::glm Threads::Threads)
    target_compile_definitions(vksplat_native_core PRIVATE ${VKSPLAT_PLATFORM})
    set_target_properties(vksplat_native_core PROPERTIES
        POSITION_INDEPENDENT_CODE TRUE
        CXX_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN TRUE
    )
    add_library(vksplat_native_session SHARED $<TARGET_OBJECTS:vksplat_native_core> src/native_session.cpp)
    target_link_libraries(vksplat_native_session PRIVATE Vulkan::Vulkan glm::glm Threads::Threads)
    target_compile_definitions(vksplat_native_session PRIVATE VKSPLAT_SESSION_BUILD ${VKSPLAT_PLATFORM})
    target_include_directories(vksplat_native_session PUBLIC
        "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
        "$<INSTALL_INTERFACE:include>"
    )
    set_target_properties(vksplat_native_session PROPERTIES
        CXX_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN TRUE
        SOVERSION 1
    )
    install(TARGETS vksplat_native_session LIBRARY DESTINATION lib RUNTIME DESTINATION bin ARCHIVE DESTINATION lib)
    install(FILES include/vksplat_session.h DESTINATION include)

    if(VKSPLAT_BUILD_C7B_TRANSPORT_FIXTURE)
        add_library(vksplat_c7b_transport_fixture SHARED $<TARGET_OBJECTS:vksplat_native_core> src/native_session.cpp)
        target_link_libraries(vksplat_c7b_transport_fixture PRIVATE Vulkan::Vulkan glm::glm Threads::Threads)
        target_compile_definitions(vksplat_c7b_transport_fixture PRIVATE
            VKSPLAT_SESSION_BUILD VKSPLAT_C7B_TRANSPORT_FIXTURE ${VKSPLAT_PLATFORM})
        target_include_directories(vksplat_c7b_transport_fixture PUBLIC include tests)
        set_target_properties(vksplat_c7b_transport_fixture PROPERTIES
            CXX_VISIBILITY_PRESET hidden
            VISIBILITY_INLINES_HIDDEN TRUE
        )
        if(VKSPLAT_C7B_REGISTERED_CHECKPOINT)
            find_package(Python3 REQUIRED COMPONENTS Interpreter)
            set(c7b_seed_dir "${CMAKE_CURRENT_BINARY_DIR}/c7b_registered_seed")
            add_custom_target(vksplat_c7b_registered_seed
                COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/generate_native_c7b_registered_seed.py"
                    "${VKSPLAT_C7B_REGISTERED_CHECKPOINT}" "${VKSPLAT_C7B_REGISTERED_RECEIPT}"
                    "${c7b_seed_dir}/native_c7b_registered_seed.inc"
                BYPRODUCTS "${c7b_seed_dir}/native_c7b_registered_seed.inc"
                VERBATIM
            )
            add_dependencies(vksplat_c7b_transport_fixture vksplat_c7b_registered_seed)
            target_include_directories(vksplat_c7b_transport_fixture PRIVATE "${c7b_seed_dir}")
            target_compile_definitions(vksplat_c7b_transport_fixture PRIVATE VKSPLAT_C7B_REGISTERED_SEED)
        endif()
    endif()

    include(CTest)
    if(BUILD_TESTING)
        add_executable(test_deterministic_backward_plan tests/test_deterministic_backward_plan.cpp)
        add_test(NAME deterministic_backward_plan_cpu COMMAND test_deterministic_backward_plan)
        add_executable(test_native_optimizer_cursor tests/test_native_optimizer_cursor.cpp)
        target_include_directories(test_native_optimizer_cursor PRIVATE include)
        add_test(NAME native_optimizer_cursor_cpu COMMAND test_native_optimizer_cursor)
        add_executable(test_native_measured_map_transfer tests/test_native_measured_map_transfer.cpp
            $<TARGET_OBJECTS:vksplat_native_core>)
        target_link_libraries(test_native_measured_map_transfer PRIVATE Vulkan::Vulkan glm::glm Threads::Threads)
        target_compile_definitions(test_native_measured_map_transfer PRIVATE ${VKSPLAT_PLATFORM})
        target_include_directories(test_native_measured_map_transfer PRIVATE src)
        add_test(NAME native_measured_map_transfer_cpu COMMAND test_native_measured_map_transfer)
        add_executable(test_native_measured_slot_transfer tests/test_native_measured_slot_transfer.cpp
            $<TARGET_OBJECTS:vksplat_native_core>)
        target_link_libraries(test_native_measured_slot_transfer PRIVATE Vulkan::Vulkan glm::glm Threads::Threads)
        target_compile_definitions(test_native_measured_slot_transfer PRIVATE ${VKSPLAT_PLATFORM})
        target_include_directories(test_native_measured_slot_transfer PRIVATE src)
        add_test(NAME native_measured_slot_transfer_cpu COMMAND test_native_measured_slot_transfer)
        add_executable(test_native_measured_checkpoint_codec tests/test_native_measured_checkpoint_codec.cpp
            $<TARGET_OBJECTS:vksplat_native_core>)
        target_link_libraries(test_native_measured_checkpoint_codec PRIVATE
            vksplat_native_session Vulkan::Vulkan glm::glm Threads::Threads)
        target_compile_definitions(test_native_measured_checkpoint_codec PRIVATE ${VKSPLAT_PLATFORM})
        target_include_directories(test_native_measured_checkpoint_codec PRIVATE src include)
        add_test(NAME native_measured_checkpoint_codec_cpu COMMAND test_native_measured_checkpoint_codec)
        if(VKSPLAT_C7B_REGISTERED_CHECKPOINT)
            add_test(NAME native_c7b_registered_seed_cpu
                COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_native_c7b_registered_seed.py"
                    "${VKSPLAT_C7B_REGISTERED_CHECKPOINT}" "${VKSPLAT_C7B_REGISTERED_RECEIPT}")
        endif()
        add_library(test_native_training_owner OBJECT tests/test_native_training_owner.cpp)
        target_include_directories(test_native_training_owner PRIVATE src)
        target_compile_definitions(test_native_training_owner PRIVATE ${VKSPLAT_PLATFORM})
        target_link_libraries(test_native_training_owner PRIVATE Vulkan::Vulkan glm::glm)
        add_executable(test_native_session tests/test_native_session.c)
        target_link_libraries(test_native_session PRIVATE vksplat_native_session)
        add_test(NAME native_session_cpu COMMAND test_native_session)
        # Opt-in live Radeon test. Run with the external GPU lease and pinned shader/seed paths.
        add_executable(test_native_mixed_lifecycle src/native_session.cpp $<TARGET_OBJECTS:vksplat_native_core>)
        target_link_libraries(test_native_mixed_lifecycle PRIVATE Vulkan::Vulkan glm::glm Threads::Threads)
        target_compile_definitions(test_native_mixed_lifecycle PRIVATE VKSPLAT_SESSION_BUILD
            VKSPLAT_NATIVE_MIXED_LIFECYCLE_TEST ${VKSPLAT_PLATFORM})
        target_include_directories(test_native_mixed_lifecycle PRIVATE include tests)
        add_executable(bench_mixed_perm_perf src/native_session.cpp $<TARGET_OBJECTS:vksplat_native_core>)
        target_link_libraries(bench_mixed_perm_perf PRIVATE Vulkan::Vulkan glm::glm Threads::Threads)
        target_compile_definitions(bench_mixed_perm_perf PRIVATE VKSPLAT_SESSION_BUILD
            VKSPLAT_MIXED_PERM_PERF_BENCH ${VKSPLAT_PLATFORM})
        target_include_directories(bench_mixed_perm_perf PRIVATE include tests)
        add_executable(bench_vera_apply_perf src/native_session.cpp $<TARGET_OBJECTS:vksplat_native_core>)
        target_link_libraries(bench_vera_apply_perf PRIVATE Vulkan::Vulkan glm::glm Threads::Threads)
        target_compile_definitions(bench_vera_apply_perf PRIVATE VKSPLAT_SESSION_BUILD
            VKSPLAT_VERA_APPLY_PERF_BENCH ${VKSPLAT_PLATFORM})
        target_include_directories(bench_vera_apply_perf PRIVATE include tests)
        add_executable(bench_provenance_perf src/native_session.cpp $<TARGET_OBJECTS:vksplat_native_core>)
        target_link_libraries(bench_provenance_perf PRIVATE Vulkan::Vulkan glm::glm Threads::Threads)
        target_compile_definitions(bench_provenance_perf PRIVATE VKSPLAT_SESSION_BUILD
            VKSPLAT_PROVENANCE_PERF_BENCH ${VKSPLAT_PLATFORM})
        target_include_directories(bench_provenance_perf PRIVATE include tests)
        add_executable(test_native_live_slots src/native_session.cpp $<TARGET_OBJECTS:vksplat_native_core>)
        target_link_libraries(test_native_live_slots PRIVATE Vulkan::Vulkan glm::glm Threads::Threads)
        target_compile_definitions(test_native_live_slots PRIVATE VKSPLAT_SESSION_BUILD VKSPLAT_NATIVE_SESSION_CPU_TEST
            ${VKSPLAT_PLATFORM})
        target_include_directories(test_native_live_slots PRIVATE include tests)
        add_test(NAME native_live_slots_cpu COMMAND test_native_live_slots)
        add_executable(test_native_colmap_bootstrap tests/test_native_colmap_bootstrap.c)
        target_link_libraries(test_native_colmap_bootstrap PRIVATE vksplat_native_session)
        add_test(NAME native_colmap_bootstrap_cpu COMMAND test_native_colmap_bootstrap)
        add_executable(test_native_rgbd_intake tests/test_native_rgbd_intake.c)
        target_link_libraries(test_native_rgbd_intake PRIVATE vksplat_native_session)
        add_test(NAME native_rgbd_intake_cpu COMMAND test_native_rgbd_intake)
        add_executable(test_native_packed_rgbd_readback tests/test_native_packed_rgbd_readback.cpp)
        target_include_directories(test_native_packed_rgbd_readback PRIVATE src include)
        add_test(NAME native_packed_rgbd_readback_cpu COMMAND test_native_packed_rgbd_readback)
        add_executable(test_native_depth_objective tests/test_native_depth_objective.cpp
            $<TARGET_OBJECTS:vksplat_native_core>)
        target_link_libraries(test_native_depth_objective PRIVATE Vulkan::Vulkan glm::glm Threads::Threads)
        target_compile_definitions(test_native_depth_objective PRIVATE ${VKSPLAT_PLATFORM})
        target_include_directories(test_native_depth_objective PRIVATE src include)
        add_test(NAME native_depth_objective_cpu COMMAND test_native_depth_objective)
        add_executable(test_native_device_init tests/test_native_device_init.c)
        target_link_libraries(test_native_device_init PRIVATE vksplat_native_session)
        add_test(NAME native_device_init_no_icd COMMAND test_native_device_init)
        set_tests_properties(native_device_init_no_icd PROPERTIES
            ENVIRONMENT "VK_DRIVER_FILES=/dev/null;VK_ICD_FILENAMES=/dev/null")
        if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
            if(VKSPLAT_BUILD_C7B_TRANSPORT_FIXTURE)
                add_executable(test_native_c7b_transport_fixture tests/test_native_c7b_transport_fixture.c)
                target_link_libraries(test_native_c7b_transport_fixture PRIVATE
                    vksplat_c7b_transport_fixture ${CMAKE_DL_LIBS})
                add_test(NAME native_c7b_transport_fixture_no_icd COMMAND test_native_c7b_transport_fixture)
                set_tests_properties(native_c7b_transport_fixture_no_icd PROPERTIES
                    ENVIRONMENT "VK_DRIVER_FILES=/dev/null;VK_ICD_FILENAMES=/dev/null")
            endif()
            add_executable(test_native_command_discard tests/test_native_command_discard.cpp
                $<TARGET_OBJECTS:vksplat_native_core>)
            target_link_libraries(test_native_command_discard PRIVATE Vulkan::Vulkan glm::glm Threads::Threads)
            target_compile_definitions(test_native_command_discard PRIVATE ${VKSPLAT_PLATFORM})
            target_include_directories(test_native_command_discard PRIVATE src)
            add_test(NAME native_command_discard_cpu COMMAND test_native_command_discard)
            set_tests_properties(native_command_discard_cpu PROPERTIES
                ENVIRONMENT "VK_DRIVER_FILES=/dev/null;VK_ICD_FILENAMES=/dev/null")
            add_executable(test_native_render_state tests/test_native_render_state.cpp
                $<TARGET_OBJECTS:vksplat_native_core>)
            target_link_libraries(test_native_render_state PRIVATE Vulkan::Vulkan glm::glm Threads::Threads)
            target_compile_definitions(test_native_render_state PRIVATE ${VKSPLAT_PLATFORM})
            target_include_directories(test_native_render_state PRIVATE src)
            add_test(NAME native_render_state_cpu COMMAND test_native_render_state)
            add_executable(test_native_loss_readback tests/test_native_loss_readback.cpp
                $<TARGET_OBJECTS:vksplat_native_core>)
            target_link_libraries(test_native_loss_readback PRIVATE Vulkan::Vulkan glm::glm Threads::Threads)
            target_compile_definitions(test_native_loss_readback PRIVATE ${VKSPLAT_PLATFORM})
            target_include_directories(test_native_loss_readback PRIVATE src)
            add_test(NAME native_loss_readback_cpu COMMAND test_native_loss_readback)
            set_tests_properties(native_loss_readback_cpu PROPERTIES
                ENVIRONMENT "VK_DRIVER_FILES=/dev/null;VK_ICD_FILENAMES=/dev/null")
            add_executable(test_native_device_rollback tests/test_native_device_init.c tests/mock_device_init_failure.c)
            target_link_libraries(test_native_device_rollback PRIVATE vksplat_native_session Vulkan::Vulkan)
            target_compile_definitions(test_native_device_rollback PRIVATE VKSPLAT_TEST_MOCK_VULKAN)
            set_target_properties(test_native_device_rollback PROPERTIES ENABLE_EXPORTS TRUE)
            add_test(NAME native_device_init_partial_rollback COMMAND test_native_device_rollback)
            set_tests_properties(native_device_init_partial_rollback PROPERTIES
                ENVIRONMENT "VK_DRIVER_FILES=/dev/null;VK_ICD_FILENAMES=/dev/null")
        endif()
    endif()
endif()
