# Tests of the native emulator (modules/emu), included by tests/CMakeLists.txt
# only when the module was found (TRS_EMU_FOUND). They link trs-emu (and so
# the static unicorn) and read their fixtures from tests/data/.
foreach(_t test_emu_smoke test_emu_reg_names test_emu_core test_emu_timeline test_emu_sca25519)
    add_executable(${_t} ${CMAKE_CURRENT_LIST_DIR}/${_t}.cpp)
    target_link_libraries(${_t} PRIVATE trs-emu GTest::gtest_main)
    target_compile_definitions(${_t} PRIVATE TRS_EMU_TEST_DATA="${CMAKE_CURRENT_LIST_DIR}/data")
    gtest_discover_tests(${_t})
endforeach()

# The timeline dialog's native run (modules/timeline/timeline_native_gui.cpp,
# compiled in here so no widget code is linked), with the viewer's loader.
add_executable(test_emu_gui ${CMAKE_CURRENT_LIST_DIR}/test_emu_gui.cpp
               ${CMAKE_SOURCE_DIR}/modules/timeline/timeline_native_gui.cpp)
target_link_libraries(test_emu_gui PRIVATE trs-emu GTest::gtest_main)
target_include_directories(test_emu_gui PRIVATE ${CMAKE_SOURCE_DIR}/modules/timeline ${CMAKE_SOURCE_DIR}/inc)
trs_link_modules(test_emu_gui)
target_compile_definitions(test_emu_gui PRIVATE TRS_EMU_TEST_DATA="${CMAKE_CURRENT_LIST_DIR}/data")
gtest_discover_tests(test_emu_gui)

# The configure-time capstone version check (cmake/capstone_version.cmake)
add_test(NAME test_emu_capstone_version
         COMMAND ${CMAKE_COMMAND} -DEMU_DIR=${CMAKE_CURRENT_LIST_DIR}/..
                 -DWORK=${CMAKE_CURRENT_BINARY_DIR}/emu_capstone_version
                 -DREAL_HEADER=${TRS_CAPSTONE_INCLUDE_DIR}/capstone/capstone.h
                 -P ${CMAKE_CURRENT_LIST_DIR}/capstone_version_test.cmake)
