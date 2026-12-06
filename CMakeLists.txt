cmake_minimum_required(VERSION 3.16)
project(trs-viewer VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_AUTOMOC ON)
set(CMAKE_AUTORCC ON)

# Sanitizers for hunting memory errors and leaks, applied to the app and to
# every test target (see tools/run_asan.sh):
#   cmake -B build-asan -DTRS_SANITIZE=address,undefined -DBUILD_TESTS=ON
set(TRS_SANITIZE "" CACHE STRING
    "-fsanitize= list for the app and the tests, e.g. address,undefined (empty: off)")
if(TRS_SANITIZE)
    message(STATUS "Sanitizers: ${TRS_SANITIZE}")
    add_compile_options(-fsanitize=${TRS_SANITIZE} -fno-omit-frame-pointer)
    add_link_options(-fsanitize=${TRS_SANITIZE})
    set(TRS_OPT_FLAGS -O1)               # readable stacks; -O2 hides frames
else()
    set(TRS_OPT_FLAGS -O2 -march=native)
endif()

# Line coverage of the tests (tools/coverage.sh):
#   cmake -B build-cov -DBUILD_TESTS=ON -DTRS_COVERAGE=ON
option(TRS_COVERAGE "Build with gcov instrumentation for test coverage" OFF)
if(TRS_COVERAGE)
    message(STATUS "Coverage instrumentation on")
    add_compile_options(--coverage -fno-inline)
    add_link_options(--coverage)
    set(TRS_OPT_FLAGS -O0)
endif()

# No build type given: Release, so NDEBUG turns off Eigen's internal asserts
# (on in every hot matrix loop otherwise). Sanitizer builds keep them, and
# -DCMAKE_BUILD_TYPE=Debug (the test build) does too.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES AND NOT TRS_SANITIZE AND NOT TRS_COVERAGE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
    message(STATUS "No CMAKE_BUILD_TYPE given: Release")
endif()

# Qt 6 only (code paths for Qt < 6.5 are kept: Ubuntu 22.04 and Debian 12
# ship older Qt 6 releases).
#
# The base modules and Svg are looked up in two steps on purpose:
# find_package(Qt6 COMPONENTS ...) fails as a whole when any single component
# is missing, so checking Svg separately lets the error name the package you
# actually need to install.
find_package(Qt6 QUIET COMPONENTS Core Gui Widgets)
if(NOT Qt6_FOUND)
    find_package(Qt6Core QUIET)
    if(Qt6Core_FOUND)
        message(FATAL_ERROR
            "Qt6 was found, but its Gui or Widgets module could not be loaded.\n"
            "Usually the OpenGL development headers are missing (Ubuntu 22.04):\n"
            "  Debian / Ubuntu: sudo apt install libgl-dev\n"
            "  Fedora / RHEL:   sudo dnf install mesa-libGL-devel\n"
            "Or run scripts/install-deps.sh. Reconfigure with --log-level=debug for details.")
    endif()
    message(FATAL_ERROR
        "Qt6 (Core, Gui, Widgets, Svg) could not be found.\n"
        "Run scripts/install-deps.sh, or see the Installation section of README.md.")
endif()
find_package(Qt6 QUIET COMPONENTS Svg)
if(NOT Qt6Svg_FOUND)
    message(FATAL_ERROR
        "Qt6 was found, but its Svg module is missing (needed for the app icon).\n"
        "  Fedora / RHEL:   sudo dnf install qt6-qtsvg-devel\n"
        "  Debian / Ubuntu: sudo apt install qt6-svg-dev\n"
        "  Arch:            sudo pacman -S qt6-svg\n"
        "  openSUSE:        sudo zypper install qt6-svg-devel\n"
        "Or run scripts/install-deps.sh, which installs every dependency.")
endif()
set(QT_LIBS Qt6::Core Qt6::Gui Qt6::Widgets Qt6::Svg)
# Core alone, for the headless targets: chain.cpp needs QString and QJson*
# but nothing from the widget stack.
set(QT_LIBS_CORE Qt6::Core)

# ---------------------------------------------------------------------------
# OpenMP
# ---------------------------------------------------------------------------
find_package(OpenMP REQUIRED)
find_package(ZLIB REQUIRED)
message(STATUS "OpenMP version: ${OpenMP_CXX_VERSION}")

# ---------------------------------------------------------------------------
# Eigen3 — try system package first, then FetchContent
# ---------------------------------------------------------------------------
# Any version from 3.3 on, Eigen 5 too (its package config refuses a "3.3"
# request because the major version differs).
find_package(Eigen3 QUIET NO_MODULE)
if(Eigen3_FOUND AND Eigen3_VERSION VERSION_LESS 3.3)
    set(Eigen3_FOUND FALSE)
endif()
if(Eigen3_FOUND)
    message(STATUS "Using system Eigen3 ${Eigen3_VERSION}")
else()
    message(STATUS "Eigen3 not found as system package — fetching 3.4.0 via FetchContent")
    include(FetchContent)
    FetchContent_Declare(
        eigen
        GIT_REPOSITORY https://gitlab.com/libeigen/eigen.git
        GIT_TAG        3.4.0
        GIT_SHALLOW    TRUE
        GIT_PROGRESS   TRUE
    )
    set(EIGEN_BUILD_DOC   OFF CACHE BOOL "" FORCE)
    set(BUILD_TESTING     OFF CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(eigen)
endif()

# ---------------------------------------------------------------------------
# Python3 + NumPy (for CPA leakage model scripting)
# ---------------------------------------------------------------------------
find_package(Python3 REQUIRED COMPONENTS Interpreter Development NumPy)
message(STATUS "Python3 version: ${Python3_VERSION}")
message(STATUS "NumPy include:   ${Python3_NumPy_INCLUDE_DIRS}")

set(SOURCES
    resources.qrc
    src/main.cpp
    src/crash_handler.cpp
    inc/crash_handler.h
    src/mainwindow.cpp
    inc/npz.h
    inc/bit_scan.h
    src/plot_widget.cpp
    src/theme.cpp
    src/figure.cpp
    inc/figure.h
    src/figure_dialog.cpp
    inc/figure_dialog.h
    src/param_dialog.cpp
    inc/param_dialog.h
    src/gui_common.cpp
    src/draw_on_plot.cpp
    inc/draw_on_plot.h
    inc/gui_common.h
    inc/freq_entry.h
    src/heatmap_window.cpp
    inc/heatmap_window.h
    src/result_view.cpp
    src/transform_editors_gui.cpp
    src/chain_editor_gui.cpp
    inc/result_view.h
    inc/workspace.h
    src/analysis_registry.cpp
    inc/analysis_registry.h
    src/chain_step_registry.cpp
    inc/chain_step_registry.h
    src/combine_dialog.cpp
    inc/combine_dialog.h
    inc/theme.h
    inc/dcor.h
    inc/ttest_dcor.h
    inc/ttest_run.h
    inc/pattern_align.h
    inc/chain.h
    src/flow_layout.cpp
    inc/flow_layout.h
    src/job_manager.cpp
    inc/job_manager.h
    src/heatmap_widget.cpp
    inc/mainwindow.h
    inc/plot_widget.h
    inc/heatmap_widget.h
    inc/spectral.h
    inc/cpa.h
    inc/snr.h
)

# The core: trace files, processing and every analysis, with no GUI (Qt Core
# only). Linked by the app, the tests and trs-cli, so all of them compute the
# same way.
add_library(trs-core STATIC
    src/trs_file.cpp
    src/alignment_state.cpp
    src/npy.cpp
    src/npz.cpp
    src/shifts_io.cpp
    src/processing.cpp
    src/dsp.cpp
    src/transform_registry.cpp
    src/file_format.cpp
    src/transforms_builtin.cpp
    src/snr.cpp
    src/ttest.cpp
    src/ttest_run.cpp
    src/trace_window.cpp
    src/trace_writers.cpp
    src/ttest_bivariate.cpp
    src/dcor.cpp
    src/ttest_dcor.cpp
    src/pattern_align.cpp
    src/cpa.cpp
    src/bit_scan.cpp
    src/xcorr.cpp
    src/align.cpp
    src/spectral.cpp
    src/chain.cpp
    src/label_def.cpp
    src/memory_info.cpp
    src/ta/dataset.cpp
    src/ta/target.cpp
    src/ta/class_stats.cpp
    src/ta/poi.cpp
    src/ta/model.cpp
    src/ta/metrics.cpp
    src/ta/config.cpp
    src/ta/io.cpp
    src/ta/run.cpp
    src/ta/scan.cpp
)
target_include_directories(trs-core PUBLIC src inc)
target_link_libraries(trs-core PUBLIC ${QT_LIBS_CORE} OpenMP::OpenMP_CXX Eigen3::Eigen ZLIB::ZLIB)
# PUBLIC: everything linking the core is built the same way. Eigen's object
# layout and allocator depend on -march, and Eigen objects cross the boundary.
target_compile_options(trs-core PUBLIC ${TRS_OPT_FLAGS})
target_compile_options(trs-core PRIVATE -g -Wall -Wextra -Wno-unused-parameter)

# Modules: every folder under modules/ (docs/modules.md). Their sources are
# found here, so adding a module needs no edit to this file. They are an
# OBJECT library, not part of trs-core, on purpose: a module registers itself
# from a file-level static, and the linker drops such an object from a static
# library because nothing refers to it. Programs that should have the modules
# call trs_link_modules().
#
# A file named *_gui.cpp (or *_gui.h) is the GUI part of a module: it may use
# Qt Widgets and the app's GUI headers, and goes into the viewer only
# (trs_link_gui_modules(), below, once the viewer's own objects exist).
# Everything else is core: no widgets, linked into trs-cli too.
file(GLOB_RECURSE TRS_MODULE_SOURCES CONFIGURE_DEPENDS
     ${CMAKE_SOURCE_DIR}/modules/*.cpp ${CMAKE_SOURCE_DIR}/modules/*.h)
# A module's own tests (modules/<m>/tests/) are built by tests/CMakeLists.txt.
list(FILTER TRS_MODULE_SOURCES EXCLUDE REGEX "/modules/[^/]+/tests/")
# A module with its own modules/<m>/module.cmake builds itself (optional
# dependencies, its own targets): it is left out of the glob here and its
# module.cmake is included below, once trs_link_gui_modules() exists.
file(GLOB TRS_SELF_MODULES ${CMAKE_SOURCE_DIR}/modules/*/module.cmake)
foreach(_mc ${TRS_SELF_MODULES})
    get_filename_component(_md ${_mc} DIRECTORY)
    get_filename_component(_mn ${_md} NAME)
    list(FILTER TRS_MODULE_SOURCES EXCLUDE REGEX "/modules/${_mn}/")
endforeach()
set(TRS_MODULE_GUI_SOURCES ${TRS_MODULE_SOURCES})
list(FILTER TRS_MODULE_GUI_SOURCES INCLUDE REGEX "_gui\\.(cpp|h)$")
list(FILTER TRS_MODULE_SOURCES EXCLUDE REGEX "_gui\\.(cpp|h)$")
add_library(trs-modules OBJECT ${TRS_MODULE_SOURCES})
target_link_libraries(trs-modules PUBLIC trs-core)
target_compile_options(trs-modules PRIVATE -g -Wall -Wextra -Wno-unused-parameter)
function(trs_link_modules target)
    target_sources(${target} PRIVATE $<TARGET_OBJECTS:trs-modules>)
endfunction()

# The embedded Python interpreter (CPA leakage models, trs-cli class functions).
add_library(trs-python STATIC src/leakage_model.cpp inc/leakage_model.h)
target_include_directories(trs-python PUBLIC ${Python3_NumPy_INCLUDE_DIRS})
target_link_libraries(trs-python PUBLIC trs-core Python3::Python Python3::NumPy)
target_compile_options(trs-python PRIVATE -g -Wall -Wextra -Wno-unused-parameter)
# Where libpython is a static library, extension modules (NumPy) resolve the
# Python API from the executable itself, so it has to export those symbols.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_link_options(trs-python INTERFACE -rdynamic)
endif()

# Everything but main() is one object library, linked into the app and into
# the GUI soak test (tests/gui_soak.cpp), so it is compiled once.
set(APP_SOURCES ${SOURCES})
list(REMOVE_ITEM APP_SOURCES src/main.cpp)
add_library(trs-viewer-objs OBJECT ${APP_SOURCES})
target_link_libraries(trs-viewer-objs PUBLIC ${QT_LIBS} trs-core trs-python)
target_include_directories(trs-viewer-objs PUBLIC src inc)
target_compile_options(trs-viewer-objs PUBLIC
    ${TRS_OPT_FLAGS}
    -g
    -Wall
    -Wextra
    -Wno-unused-parameter
)

# The GUI parts of the modules (see trs-modules above).
add_library(trs-modules-gui OBJECT ${TRS_MODULE_GUI_SOURCES})
target_link_libraries(trs-modules-gui PUBLIC ${QT_LIBS} trs-core trs-python)
target_include_directories(trs-modules-gui PUBLIC src inc)
target_compile_options(trs-modules-gui PRIVATE ${TRS_OPT_FLAGS} -g -Wall -Wextra -Wno-unused-parameter)
# Self-built modules (module.cmake) add their libraries to the global
# property TRS_GUI_MODULE_LIBS; they are linked here too.
function(trs_link_gui_modules target)
    trs_link_modules(${target})
    target_sources(${target} PRIVATE $<TARGET_OBJECTS:trs-modules-gui>)
    get_property(_libs GLOBAL PROPERTY TRS_GUI_MODULE_LIBS)
    if(_libs)
        target_link_libraries(${target} PRIVATE ${_libs})
    endif()
endfunction()
foreach(_mc ${TRS_SELF_MODULES})
    include(${_mc})
endforeach()

add_executable(trs-viewer src/main.cpp)
target_link_libraries(trs-viewer PRIVATE trs-viewer-objs)
trs_link_gui_modules(trs-viewer)

# Function names in the crash log's backtrace (src/crash_handler.cpp).
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_link_options(trs-viewer PRIVATE -rdynamic)
endif()

# Command-line tools (template attacks), no GUI: docs/cli.md.
option(BUILD_CLI "Build trs-cli" ON)
if(BUILD_CLI)
    add_executable(trs-cli src/cli/main.cpp src/cli/cli_common.cpp src/cli/cli_common.h
                           src/cli/ta_cmd.cpp src/cli/ta_cmd.h)
    target_link_libraries(trs-cli PRIVATE trs-core trs-python)
    trs_link_modules(trs-cli)
    target_compile_options(trs-cli PRIVATE -g -Wall -Wextra -Wno-unused-parameter)
    target_compile_definitions(trs-cli PRIVATE TRS_VERSION="${PROJECT_VERSION}")
endif()

# ---------------------------------------------------------------------------
# Install (make install, or cmake --install build): the programs, a desktop
# launcher and the icon.
# ---------------------------------------------------------------------------
include(GNUInstallDirs)
install(TARGETS trs-viewer RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
if(BUILD_CLI)
    install(TARGETS trs-cli RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    install(FILES resources/trs-viewer.desktop DESTINATION ${CMAKE_INSTALL_DATADIR}/applications)
    install(FILES docs/logo.svg DESTINATION ${CMAKE_INSTALL_DATADIR}/icons/hicolor/scalable/apps
            RENAME trs-viewer.svg)
endif()

# ---------------------------------------------------------------------------
# Optional test suite (non-GUI; requires GoogleTest fetched at configure time)
# Usage:  cmake -DBUILD_TESTS=ON ..  then  ctest --output-on-failure
# ---------------------------------------------------------------------------
option(BUILD_TESTS "Build the unit test suite" OFF)
if(BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
