# trs_capstone_header_version(<capstone.h> <out_var>): sets <out_var> to
# "<CS_API_MAJOR>.<CS_API_MINOR>" read from the header, or "" when the header
# is missing or does not define both. Used by module.cmake (the emulator is
# written against capstone 5.0: cs_arm, the register enums and the generated
# reg_names_table.inc) and by tests/capstone_version_test.cmake.
function(trs_capstone_header_version header out_var)
    set(_v "")
    if(EXISTS "${header}")
        file(STRINGS "${header}" _lines REGEX "^[ \t]*#[ \t]*define[ \t]+CS_API_(MAJOR|MINOR)[ \t]")
        set(_maj "")
        set(_min "")
        foreach(_l IN LISTS _lines)
            if(_l MATCHES "CS_API_MAJOR[ \t]+([0-9]+)")
                set(_maj "${CMAKE_MATCH_1}")
            elseif(_l MATCHES "CS_API_MINOR[ \t]+([0-9]+)")
                set(_min "${CMAKE_MATCH_1}")
            endif()
        endforeach()
        if(NOT _maj STREQUAL "" AND NOT _min STREQUAL "")
            set(_v "${_maj}.${_min}")
        endif()
    endif()
    set(${out_var} "${_v}" PARENT_SCOPE)
endfunction()
