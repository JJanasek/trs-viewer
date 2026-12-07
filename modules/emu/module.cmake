# Native instruction emulator (modules/emu): a C++ port of sca-sim-trace's
# timeline emulator, built on the unicorn 2.1.4 and capstone 5.0 libraries
# that ship in the sca-sim-trace venv. Optional: when they are not found the
# app builds without it and the timeline keeps running sca-sim-trace through
# Python (modules/timeline/timeline_gui.cpp).
#
# Licence: unicorn is GPLv2. A trs-viewer binary built with this module
# contains GPLv2 code; -DTRS_NATIVE_EMU=OFF leaves it out.
#
# The root CMakeLists.txt keeps this folder out of the module glob (a
# module.cmake opts a module out) and includes this file once
# trs_link_gui_modules() exists. Sets TRS_EMU_FOUND, which makes
# tests/CMakeLists.txt include tests/tests.cmake.

set(TRS_NATIVE_EMU AUTO CACHE STRING
    "Native instruction emulator: AUTO (if unicorn+capstone are found), ON (required), OFF")
set_property(CACHE TRS_NATIVE_EMU PROPERTY STRINGS AUTO ON OFF)
set(TRS_SCASIM_SITE "" CACHE PATH
    "site-packages of the sca-sim-trace venv (holds unicorn/ and capstone/); empty: search")

set(TRS_EMU_FOUND FALSE)
set(_emu_dir ${CMAKE_CURRENT_LIST_DIR})

# Any CMake spelling of off/on (off, NO, 0, FALSE, on, TRUE …): OFF must
# never link the GPLv2 unicorn by accident.
string(TOUPPER "${TRS_NATIVE_EMU}" _emu_mode)
if(_emu_mode STREQUAL "AUTO")
elseif(_emu_mode MATCHES "^(OFF|NO|N|FALSE|0|IGNORE|NOTFOUND)$")
    set(_emu_mode OFF)
elseif(_emu_mode MATCHES "^(ON|YES|Y|TRUE|1)$")
    set(_emu_mode ON)
else()
    message(FATAL_ERROR "TRS_NATIVE_EMU='${TRS_NATIVE_EMU}': use AUTO, ON or OFF")
endif()
if(_emu_mode STREQUAL "OFF")
    message(STATUS "Native emulator: off (TRS_NATIVE_EMU=OFF); timelines run sca-sim-trace through Python")
    return()
endif()

# Where unicorn + capstone are: TRS_SCASIM_SITE, else $SCASIM_DIR/.venv,
# ~/sca/sca-sim-trace/.venv, the tools/setup_native_emu.sh venv, python3's own.
set(_emu_site "${TRS_SCASIM_SITE}")
if(NOT _emu_site)
    set(_emu_cands)
    if(DEFINED ENV{SCASIM_DIR})
        file(GLOB _g "$ENV{SCASIM_DIR}/.venv/lib/python3*/site-packages")
        list(APPEND _emu_cands ${_g})
    endif()
    file(GLOB _g "$ENV{HOME}/sca/sca-sim-trace/.venv/lib/python3*/site-packages")
    list(APPEND _emu_cands ${_g})
    # Without sca-sim-trace: the venv tools/setup_native_emu.sh makes
    # (pip's unicorn 2.1.4 + capstone 5.0 wheels ship the static library and
    # the headers), then wherever python3 itself finds them (pip --user, a
    # system install).
    file(GLOB _g "$ENV{HOME}/.local/share/trs-viewer/emu-venv/lib/python3*/site-packages")
    list(APPEND _emu_cands ${_g})
    find_program(_emu_py NAMES python3 python)
    if(_emu_py)
        execute_process(COMMAND ${_emu_py} -c
            "import os,unicorn,capstone;print(os.path.dirname(os.path.dirname(unicorn.__file__)));print(os.path.dirname(os.path.dirname(capstone.__file__)))"
            OUTPUT_VARIABLE _emu_py_out ERROR_QUIET RESULT_VARIABLE _emu_py_rc
            OUTPUT_STRIP_TRAILING_WHITESPACE)
        if(_emu_py_rc EQUAL 0)
            string(REPLACE "\n" ";" _emu_py_out "${_emu_py_out}")
            list(GET _emu_py_out 0 _emu_py_uc)
            list(APPEND _emu_cands "${_emu_py_uc}")
        endif()
        file(GLOB _g "$ENV{HOME}/.local/lib/python3*/site-packages")
        list(APPEND _emu_cands ${_g})
    endif()
    foreach(_c ${_emu_cands})
        if(EXISTS "${_c}/unicorn/lib/libunicorn.a" AND EXISTS "${_c}/capstone/lib/libcapstone.so")
            set(_emu_site "${_c}")
            break()
        endif()
    endforeach()
endif()

# find_* results are cached: drop them when the venv changes.
if(NOT "${_emu_site}" STREQUAL "${_TRS_EMU_LAST_SITE}")
    unset(TRS_UNICORN_LIBRARY CACHE)
    unset(TRS_CAPSTONE_INCLUDE_DIR CACHE)
    unset(TRS_CAPSTONE_RUNTIME CACHE)
endif()
set(_TRS_EMU_LAST_SITE "${_emu_site}" CACHE INTERNAL "")

# Static unicorn only: it is linked into the executables (no run-time
# dependency on the venv), its internal symbols made local first (below).
find_library(TRS_UNICORN_LIBRARY NAMES libunicorn.a
             HINTS "${_emu_site}/unicorn/lib" NO_DEFAULT_PATH)
find_path(TRS_CAPSTONE_INCLUDE_DIR capstone/capstone.h
          HINTS "${_emu_site}/capstone/include" NO_DEFAULT_PATH)
find_file(TRS_CAPSTONE_RUNTIME libcapstone.so
          HINTS "${_emu_site}/capstone/lib" NO_DEFAULT_PATH)

set(_emu_missing "")
if(NOT TRS_UNICORN_LIBRARY)
    string(APPEND _emu_missing " unicorn/lib/libunicorn.a")
endif()
if(NOT TRS_CAPSTONE_INCLUDE_DIR)
    string(APPEND _emu_missing " capstone/include/capstone/capstone.h")
endif()
if(NOT TRS_CAPSTONE_RUNTIME)
    string(APPEND _emu_missing " capstone/lib/libcapstone.so")
endif()
if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    string(APPEND _emu_missing " (Linux only)")
endif()

macro(_trs_emu_not_found why)
    if(_emu_mode STREQUAL "ON")
        message(FATAL_ERROR "Native emulator (TRS_NATIVE_EMU=ON): ${why}")
    endif()
    message(STATUS "Native emulator: not built (${why}); timelines run sca-sim-trace through Python")
    return()
endmacro()

# try_run(SOURCES) without a bindir and file(COPY_FILE) need CMake 3.25.
if(CMAKE_VERSION VERSION_LESS 3.25)
    _trs_emu_not_found("needs CMake >= 3.25, this is ${CMAKE_VERSION}")
endif()
if(_emu_missing)
    if(_emu_site)
        _trs_emu_not_found("missing in ${_emu_site}:${_emu_missing}")
    else()
        _trs_emu_not_found("unicorn 2.1.4 + capstone 5.0 not found: run tools/setup_native_emu.sh, or set TRS_SCASIM_SITE")
    endif()
endif()

# Capstone must be 5.0 (core/ is written against its cs_arm and register
# enums; capstone_rt.cpp refuses anything else at run time). Checked here, on
# the header and on the library, so a venv upgraded to capstone 6 makes AUTO
# fall back to Python instead of failing to compile, or linking the GPLv2
# unicorn into a binary whose native path could never run.
include(${_emu_dir}/cmake/capstone_version.cmake)
trs_capstone_header_version("${TRS_CAPSTONE_INCLUDE_DIR}/capstone/capstone.h" _emu_cs_hver)
if(NOT _emu_cs_hver STREQUAL "5.0")
    if(_emu_cs_hver STREQUAL "")
        set(_emu_cs_hver "unknown")
    endif()
    _trs_emu_not_found("${TRS_CAPSTONE_INCLUDE_DIR}/capstone/capstone.h is capstone ${_emu_cs_hver}, need 5.0")
endif()
try_run(_emu_cs_run _emu_cs_compile
        SOURCES ${_emu_dir}/cmake/cs_version_check.cpp
        LINK_LIBRARIES ${CMAKE_DL_LIBS}
        COMPILE_OUTPUT_VARIABLE _emu_cs_cout
        RUN_OUTPUT_VARIABLE _emu_cs_rout
        ARGS "${TRS_CAPSTONE_RUNTIME}")
string(STRIP "${_emu_cs_rout}" _emu_cs_rout)
if(NOT _emu_cs_compile)
    _trs_emu_not_found("the capstone version check does not build: ${_emu_cs_cout}")
endif()
if(NOT _emu_cs_run EQUAL 0)
    _trs_emu_not_found("${TRS_CAPSTONE_RUNTIME} is capstone '${_emu_cs_rout}' (exit ${_emu_cs_run}), need 5.0")
endif()

# libunicorn.a holds QEMU plus a private copy of glib (g_hash_table_new,
# g_free, ...) and a crc32. Linked as is into an executable that exports its
# symbols (-rdynamic) and loads the real glib through Qt, those would
# interpose. So: pull the members the public uc_* API needs into one
# relocatable object (ld -r, like a normal link would pick them) and make
# every symbol but uc_* local. Done at configure time, once per input.
set(_emu_lib_dir ${CMAKE_BINARY_DIR}/lib)
set(_emu_ulib ${_emu_lib_dir}/libtrs-unicorn.a)
file(MAKE_DIRECTORY ${_emu_lib_dir})
if(NOT EXISTS ${_emu_ulib} OR "${TRS_UNICORN_LIBRARY}" IS_NEWER_THAN ${_emu_ulib}
   OR NOT "${TRS_UNICORN_LIBRARY}" STREQUAL "${_TRS_EMU_ULIB_FROM}")
    file(REMOVE ${_emu_ulib})
    foreach(_tool CMAKE_NM CMAKE_LINKER CMAKE_OBJCOPY CMAKE_AR)
        if(NOT ${_tool})
            _trs_emu_not_found("${_tool} is not set")
        endif()
    endforeach()
    execute_process(COMMAND ${CMAKE_NM} --defined-only ${TRS_UNICORN_LIBRARY}
                    OUTPUT_VARIABLE _nm ERROR_QUIET RESULT_VARIABLE _rc)
    string(REGEX MATCHALL "[0-9a-f]+ T uc_[A-Za-z0-9_]+" _uc_lines "${_nm}")
    set(_uc_names)
    foreach(_l ${_uc_lines})
        string(REGEX REPLACE "^[0-9a-f]+ T " "" _s "${_l}")
        list(APPEND _uc_names ${_s})
    endforeach()
    list(REMOVE_DUPLICATES _uc_names)
    set(_uc_args)
    foreach(_s ${_uc_names})
        list(APPEND _uc_args -u ${_s})
    endforeach()
    if(NOT _uc_args)
        _trs_emu_not_found("${TRS_UNICORN_LIBRARY} exports no uc_* functions")
    endif()
    execute_process(COMMAND ${CMAKE_LINKER} -r ${_uc_args} -o ${_emu_lib_dir}/trs-unicorn-all.o ${TRS_UNICORN_LIBRARY}
                    RESULT_VARIABLE _rc ERROR_VARIABLE _err)
    if(NOT _rc EQUAL 0)
        _trs_emu_not_found("ld -r of ${TRS_UNICORN_LIBRARY} failed: ${_err}")
    endif()
    execute_process(COMMAND ${CMAKE_OBJCOPY} -w --keep-global-symbol=uc_*
                            ${_emu_lib_dir}/trs-unicorn-all.o ${_emu_lib_dir}/trs-unicorn.o
                    RESULT_VARIABLE _rc ERROR_VARIABLE _err)
    file(REMOVE ${_emu_lib_dir}/trs-unicorn-all.o)
    if(NOT _rc EQUAL 0)
        _trs_emu_not_found("objcopy of the unicorn object failed: ${_err}")
    endif()
    execute_process(COMMAND ${CMAKE_AR} rcs ${_emu_ulib} ${_emu_lib_dir}/trs-unicorn.o
                    RESULT_VARIABLE _rc ERROR_VARIABLE _err)
    file(REMOVE ${_emu_lib_dir}/trs-unicorn.o)
    if(NOT _rc EQUAL 0)
        _trs_emu_not_found("ar failed: ${_err}")
    endif()
    set(_TRS_EMU_ULIB_FROM "${TRS_UNICORN_LIBRARY}" CACHE INTERNAL "")
endif()

# It must link into a PIE, run, and be 2.1.4: the cycle model hangs on
# unicorn's hook behaviour, so another version is "not found".
find_package(Threads REQUIRED)
try_run(_emu_run _emu_compile
        SOURCES ${_emu_dir}/cmake/uc_version_check.cpp
        CMAKE_FLAGS "-DINCLUDE_DIRECTORIES=${_emu_dir}/third_party/unicorn-2.1.4/include"
        LINK_LIBRARIES ${_emu_ulib} Threads::Threads m
        COMPILE_OUTPUT_VARIABLE _emu_cout
        RUN_OUTPUT_VARIABLE _emu_rout)
string(STRIP "${_emu_rout}" _emu_rout)
if(NOT _emu_compile)
    _trs_emu_not_found("${TRS_UNICORN_LIBRARY} does not link: ${_emu_cout}")
endif()
if(NOT _emu_run EQUAL 0)
    _trs_emu_not_found("${TRS_UNICORN_LIBRARY} is unicorn '${_emu_rout}' (exit ${_emu_run}), need 2.1.4")
endif()

# Capstone: copied next to the binaries and dlopen'ed by sha256
# (core/capstone_rt.cpp explains why it is not linked).
file(COPY_FILE ${TRS_CAPSTONE_RUNTIME} ${_emu_lib_dir}/trs-capstone.so ONLY_IF_DIFFERENT)
file(SHA256 ${_emu_lib_dir}/trs-capstone.so TRS_CAPSTONE_SHA256)

include(GNUInstallDirs)
# Where the installed binaries find trs-capstone.so, relative to their own
# directory: CMAKE_INSTALL_LIBDIR may be absolute (e.g. /usr/lib64), so take
# the path from bindir to libdir rather than assuming <bindir>/../<libdir>.
file(RELATIVE_PATH _emu_cs_install_rel "${CMAKE_INSTALL_FULL_BINDIR}"
     "${CMAKE_INSTALL_FULL_LIBDIR}/trs-viewer/trs-capstone.so")
add_library(trs-unicorn STATIC IMPORTED GLOBAL)
set_target_properties(trs-unicorn PROPERTIES
    IMPORTED_LOCATION ${_emu_ulib}
    INTERFACE_INCLUDE_DIRECTORIES ${_emu_dir}/third_party/unicorn-2.1.4/include
    INTERFACE_LINK_LIBRARIES "Threads::Threads;m")

file(GLOB_RECURSE _emu_sources CONFIGURE_DEPENDS
     ${_emu_dir}/core/*.cpp ${_emu_dir}/core/*.h
     ${_emu_dir}/targets/*.cpp ${_emu_dir}/targets/*.h)
add_library(trs-emu OBJECT ${_emu_sources})
target_include_directories(trs-emu PUBLIC ${_emu_dir}/core ${TRS_CAPSTONE_INCLUDE_DIR})
target_link_libraries(trs-emu PUBLIC trs-core trs-unicorn ${CMAKE_DL_LIBS})
target_compile_definitions(trs-emu
    PUBLIC TRS_HAVE_NATIVE_EMU=1
    PRIVATE TRS_CAPSTONE_SHA256="${TRS_CAPSTONE_SHA256}"
            TRS_CAPSTONE_BUILD_PATH="${_emu_lib_dir}/trs-capstone.so"
            TRS_CAPSTONE_INSTALL_REL="${_emu_cs_install_rel}")
target_compile_options(trs-emu PRIVATE -g -Wall -Wextra -Wno-unused-parameter)

# Cycle-model conformance bench (the port of gen_cyclebench_ref.py)
add_executable(trs-emu-bench ${_emu_dir}/tools/emu_bench.cpp)
target_link_libraries(trs-emu-bench PRIVATE trs-emu)

# Drop-in for `python -m scasim.timeline` (same argv): the parity harness
add_executable(trs-emu-timeline ${_emu_dir}/tools/trs_emu_timeline.cpp)
target_link_libraries(trs-emu-timeline PRIVATE trs-emu)

# The viewer and every GUI test get the emulator (trs_link_gui_modules), and
# the module GUI code sees TRS_HAVE_NATIVE_EMU and the headers.
set_property(GLOBAL APPEND PROPERTY TRS_GUI_MODULE_LIBS trs-emu)
target_link_libraries(trs-modules-gui PRIVATE trs-emu)

install(FILES ${_emu_lib_dir}/trs-capstone.so
              ${_emu_dir}/third_party/capstone-LICENSE.TXT
              ${_emu_dir}/third_party/unicorn-2.1.4/COPYING
              ${_emu_dir}/third_party/unicorn-2.1.4/COPYING.LGPL2
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/trs-viewer)

set(TRS_EMU_FOUND TRUE)
if(_emu_mode STREQUAL "AUTO")
    message(WARNING "Native emulator: TRS_NATIVE_EMU=AUTO found unicorn and turned the "
                    "native emulator on. unicorn is GPLv2, so the trs-viewer binary built "
                    "here is covered by the GPLv2 (licence: "
                    "modules/emu/third_party/unicorn-2.1.4/COPYING). Configure with "
                    "-DTRS_NATIVE_EMU=ON to accept this without the warning, or "
                    "-DTRS_NATIVE_EMU=OFF to build without it.")
endif()
message(STATUS "Native emulator: unicorn ${_emu_rout} (${TRS_UNICORN_LIBRARY}), "
               "capstone ${_emu_cs_rout} ${TRS_CAPSTONE_RUNTIME} (sha256 ${TRS_CAPSTONE_SHA256})")
