# ---------------------------------------------------------------------------
# Test suite for trs-viewer (core units, the heatmap widget, and the GUI soak test)
# Run with:  cmake -DBUILD_TESTS=ON ..  then  ctest --output-on-failure
# Memory errors and leaks: tools/run_asan.sh (configures -DTRS_SANITIZE=address,undefined)
# ---------------------------------------------------------------------------

cmake_minimum_required(VERSION 3.16)

# ---------------------------------------------------------------------------
# GoogleTest — fetched via FetchContent
# ---------------------------------------------------------------------------
include(FetchContent)
FetchContent_Declare(
    googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG        v1.14.0
    GIT_SHALLOW    TRUE
)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)
include(GoogleTest)

# Sanitizers: configure with -DTRS_SANITIZE=address,undefined (top-level
# CMakeLists.txt), which covers the app and every target here.

# The headless tests link the core library itself (trs-core, top-level
# CMakeLists.txt): no widgets, no Python.

# ---------------------------------------------------------------------------
# Helper: register a test executable and auto-discover its tests via ctest
# ---------------------------------------------------------------------------
# add_trs_test(name [source]): source defaults to <name>.cpp here.
function(add_trs_test name)
    set(src ${name}.cpp)
    if(ARGC GREATER 1)
        set(src ${ARGV1})
    endif()
    add_executable(${name} ${src})
    target_link_libraries(${name} PRIVATE trs-core GTest::gtest_main)
    target_include_directories(${name} PRIVATE ${CMAKE_SOURCE_DIR}/inc ${CMAKE_CURRENT_SOURCE_DIR}/support)
    gtest_discover_tests(${name})
endfunction()

# A test of a module's core (modules/<module>/, the files not named *_gui):
# linked with every module's core objects, the module's headers on the path.
function(add_module_test name module)
    add_trs_test(${name} ${ARGN})
    trs_link_modules(${name})
    target_include_directories(${name} PRIVATE ${CMAKE_SOURCE_DIR}/modules/${module})
endfunction()

# Every module's own tests: modules/<module>/tests/test_*.cpp, each its own
# executable, found here without a line per test (docs/modules.md, Testing).
file(GLOB TRS_MODULE_TESTS CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/modules/*/tests/test_*.cpp)
# Self-built modules (modules/<m>/module.cmake) bring their own
# tests/tests.cmake, included only when the module was found (TRS_<M>_FOUND).
foreach(_mc ${TRS_SELF_MODULES})
    get_filename_component(_md ${_mc} DIRECTORY)
    get_filename_component(_mn ${_md} NAME)
    list(FILTER TRS_MODULE_TESTS EXCLUDE REGEX "/modules/${_mn}/")
    string(TOUPPER ${_mn} _MN)
    if(TRS_${_MN}_FOUND AND EXISTS ${_md}/tests/tests.cmake)
        include(${_md}/tests/tests.cmake)
    endif()
endforeach()
foreach(src ${TRS_MODULE_TESTS})
    get_filename_component(name ${src} NAME_WE)
    get_filename_component(dir ${src} DIRECTORY)
    get_filename_component(dir ${dir} DIRECTORY)
    get_filename_component(module ${dir} NAME)
    add_module_test(${name} ${module} ${src})
endforeach()
# The CPA model test also runs the model's Python (the embedded interpreter).
if(TARGET test_cpa_model)
    target_link_libraries(test_cpa_model PRIVATE trs-python)
endif()

add_trs_test(test_processing)
add_trs_test(test_snr)
add_trs_test(test_dsp)
add_trs_test(test_trace_window)
add_trs_test(test_ttest)
add_trs_test(test_ttest_live)
add_trs_test(test_ttest_order2)
add_trs_test(test_ttest_bivariate)
add_trs_test(test_dcor)
add_trs_test(test_pattern_align)
add_trs_test(test_trs_file)
add_trs_test(test_npz)
add_trs_test(test_ta_stats)
add_trs_test(test_ta_model)
add_trs_test(test_ta_metrics)
add_trs_test(test_ta_linear)
add_trs_test(test_ta_scan)

# trs-cli itself: help and errors (the analyses are tested in-process above).
if(TARGET trs-cli)
    add_test(NAME trs_cli.help COMMAND trs-cli --help)
    add_test(NAME trs_cli.ta_help COMMAND trs-cli ta --help)
    add_test(NAME trs_cli.version COMMAND trs-cli --version)
    add_test(NAME trs_cli.bad_option COMMAND trs-cli ta poi --no-such-option 1)
    add_test(NAME trs_cli.bad_target COMMAND trs-cli ta poi --data /nonexistent --target lam:nope)
    add_test(NAME trs_cli.scan_bad_holdout COMMAND trs-cli ta scan --holdout 2 --tile 10)
    set_tests_properties(trs_cli.bad_option trs_cli.bad_target trs_cli.scan_bad_holdout PROPERTIES WILL_FAIL TRUE)
endif()
add_trs_test(test_cpa)
add_trs_test(test_bit_scan)
add_trs_test(test_align)
add_trs_test(test_xcorr)
add_trs_test(test_spectral)
add_trs_test(test_chain)
add_trs_test(test_label_def)
add_trs_test(test_transform_registry)
trs_link_modules(test_transform_registry)   # the modules' stages are checked too
add_trs_test(test_module_contract)          # every registered stage and format
trs_link_modules(test_module_contract)
add_trs_test(test_file_format)
trs_link_modules(test_file_format)          # modules/csv is the format tested

# Plain vs live t-test timing on a real TRS file — a manual benchmark, not a
# test, so it is built but not registered with ctest.
add_executable(bench_ttest_live bench_ttest_live.cpp)
target_link_libraries(bench_ttest_live PRIVATE trs-core)

# HeatmapWidget is a QWidget, so unlike the rest of the suite this target needs
# the Qt widget stack and a QApplication (created offscreen in the test's own
# main). Kept separate so the headless core tests stay free of it.
# The header must be listed too, or AUTOMOC never sees the Q_OBJECT and the
# signals link as undefined.
add_executable(test_heatmap test_heatmap.cpp
    ${CMAKE_SOURCE_DIR}/src/heatmap_widget.cpp
    ${CMAKE_SOURCE_DIR}/inc/heatmap_widget.h)
set_target_properties(test_heatmap PROPERTIES AUTOMOC ON)
target_link_libraries(test_heatmap PRIVATE GTest::gtest ${QT_LIBS})
target_include_directories(test_heatmap PRIVATE ${CMAKE_SOURCE_DIR}/inc)
gtest_discover_tests(test_heatmap)

# The GUI registries' contract (every analysis and chain step): links the
# app's objects like the soak test, but only reads the entries.
add_executable(test_gui_contract test_gui_contract.cpp)
target_link_libraries(test_gui_contract PRIVATE trs-viewer-objs GTest::gtest_main)
trs_link_gui_modules(test_gui_contract)
gtest_discover_tests(test_gui_contract)

# The shared dialog pieces (gui_common.h), offscreen.
add_executable(test_gui_common test_gui_common.cpp)
target_link_libraries(test_gui_common PRIVATE trs-viewer-objs GTest::gtest)
trs_link_gui_modules(test_gui_common)
gtest_discover_tests(test_gui_common)

add_executable(test_instruction_track test_instruction_track.cpp)
target_link_libraries(test_instruction_track PRIVATE trs-viewer-objs GTest::gtest)
trs_link_gui_modules(test_instruction_track)
gtest_discover_tests(test_instruction_track)

# The whole app driven offscreen through its menus and dialogs, one scenario
# per test (tests/gui_soak.cpp): the only test that runs MainWindow, the plots
# and the jobs together. Each scenario loops, and fails if memory keeps
# growing after the first loop. tools/run_asan.sh, run_valgrind.sh and
# run_heaptrack.sh run it under the memory tools.
add_executable(gui_soak gui_soak.cpp)
target_link_libraries(gui_soak PRIVATE trs-viewer-objs)
trs_link_gui_modules(gui_soak)
set(GUI_SOAK_SCENARIOS ttest ttest_curve average fft cpa cpa_top_curves plot_whole_trace export_npz alignment_export npy_labels combined_npy snapshots module_transform module_chain_step module_file_format patterns timeline_native snr combined quit_dialogs sigterm_during_job
    crash_quit_xcorr crash_job_during_modal crash_close_tab_drawing crash_nonmodal_other_tab)
foreach(sc ${GUI_SOAK_SCENARIOS})
    add_test(NAME gui_soak.${sc} COMMAND gui_soak --scenario ${sc} --loops 3)
    set_tests_properties(gui_soak.${sc} PROPERTIES
        ENVIRONMENT "QT_QPA_PLATFORM=offscreen;TRS_NO_CRASH_HANDLER=1"
        TIMEOUT 600)
endforeach()
