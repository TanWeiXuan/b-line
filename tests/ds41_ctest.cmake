# =====================================================================================================================
# Job 45-ds41-host-layers / sub-7 — ctest integration for the DeepSeek-V4.1-Flash (ds41) host gates.
#
# Included from the END of tests/CMakeLists.txt. Two jobs, in this order:
#
#   1. register the m8-local gates — sub-3 (Engram layers 1/14), sub-4 (candidate indexer, layers 20+), sub-5
#      (MTP / next-token), sub-6 (chunked prefill) — from the source files that are in the tree, so a sub-task only
#      has to land its .cpp for the gate to appear in ctest. A gate its own sub-task already registered with an
#      explicit xenithium_test() is left exactly as it is (its file name appears in tests/CMakeLists.txt).
#   2. put the `ds41` label on every gate whose test name starts with `ds41`, ALONGSIDE the `host` / `gpu` label
#      xenithium_test() gives it. Labels are appended, never replaced: scripts/test.sh selects `-L host` and then
#      `-L gpu`, and that keeps working unchanged. cmake/Xenithium.cmake does the same inside xenithium_test(), so
#      gates registered below this include (or with a bare add_test) are covered too.
#
# After configuring, `ctest --test-dir <build> -L ds41` and `ctest --test-dir <build> -R ds41` list the same set.
# =====================================================================================================================

# ---- 1. the m8-local gates, found by file name ----------------------------------------------------------------------
# Keywords of the four layer families this branch is adding (parent TASK.md items 1..4). <glob dir>;<pattern>.
# In src/arch/ds41 only *_test.cpp counts: that directory also holds the library sources that are compiled INTO
# xenithium_model, and a library source has no main() — registering it as a gate would break everyone's build.
set(_ds41_m8_patterns
    "${CMAKE_CURRENT_SOURCE_DIR}|ds41_engram*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}|ds41_indexer*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}|ds41_*indexer*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}|ds41_mtp*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}|ds41_chunk*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/host|ds41_engram*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/host|ds41_indexer*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/host|ds41_*indexer*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/host|ds41_mtp*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/host|ds41_chunk*.cpp"
    "${PROJECT_SOURCE_DIR}/src/arch/ds41|*engram*_test.cpp"
    "${PROJECT_SOURCE_DIR}/src/arch/ds41|*index*_test.cpp"
    "${PROJECT_SOURCE_DIR}/src/arch/ds41|*mtp*_test.cpp"
    "${PROJECT_SOURCE_DIR}/src/arch/ds41|*chunk*_test.cpp"
    )

file(READ ${CMAKE_CURRENT_SOURCE_DIR}/CMakeLists.txt _ds41_ctext)

set(_ds41_m8_added "")
set(_ds41_m8_theirs "")
set(_ds41_m8_skipped "")
foreach(_spec IN LISTS _ds41_m8_patterns)
  string(REPLACE "|" ";" _p "${_spec}")
  list(GET _p 0 _dir)
  list(GET _p 1 _pat)
  file(GLOB _hits CONFIGURE_DEPENDS "${_dir}/${_pat}")
  foreach(_f IN LISTS _hits)
    if(NOT _f MATCHES "\\.cpp$")
      continue()
    endif()
    get_filename_component(_base ${_f} NAME)                      # ds41_engram.cpp / engram_test.cpp
    string(REGEX REPLACE "\\.cpp$" "" _stem ${_base})
    string(REGEX REPLACE "^ds41_" "" _stem ${_stem})
    string(REGEX REPLACE "_test$" "" _stem ${_stem})
    string(REPLACE "_" "-" _slug ${_stem})
    set(_name "ds41-${_slug}")

    # Already in ctest (this file registered it on a previous pass, or the sub-task did it itself)?
    get_property(_done DIRECTORY PROPERTY TESTS)
    if(_name IN_LIST _done)
      continue()
    endif()
    # The sub-task registered the same source under its own name — leave that gate to it.
    string(REGEX REPLACE "\\." "\\\\." _base_re ${_base})
    if(_ds41_ctext MATCHES "${_base_re}")
      list(APPEND _ds41_m8_theirs "${_base}")
      continue()
    endif()
    # A gate has a main(). Anything else is a library source that belongs to xenithium_model, not to ctest.
    file(READ ${_f} _body)
    if(NOT _body MATCHES "(int|void)[ \t\n\r]+main[ \t]*\\(")
      list(APPEND _ds41_m8_skipped "${_base} (no main())")
      continue()
    endif()

    file(RELATIVE_PATH _rel ${CMAKE_CURRENT_SOURCE_DIR} ${_f})
    xenithium_test(${_name} SOURCE ${_rel} TIMEOUT 900 LIBS xenithium_model)
    target_include_directories(xenithium-test-${_name} PRIVATE
      ${PROJECT_SOURCE_DIR}/src/arch/ds41 ${PROJECT_SOURCE_DIR}/src/kernels ${PROJECT_SOURCE_DIR}/src)
    target_compile_options(xenithium-test-${_name} PRIVATE -ffp-contract=off -Wno-overriding-option)
    target_compile_definitions(xenithium-test-${_name} PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
    list(APPEND _ds41_m8_added "${_name} <- ${_rel}")
  endforeach()
endforeach()
list(REMOVE_DUPLICATES _ds41_m8_added)
list(REMOVE_DUPLICATES _ds41_m8_theirs)
list(REMOVE_DUPLICATES _ds41_m8_skipped)

# ---- 2. the `ds41` label on every ds41 gate ---------------------------------------------------------------------------
get_property(_ds41_all DIRECTORY PROPERTY TESTS)
set(_ds41_labelled "")
foreach(_t IN LISTS _ds41_all)
  if(_t MATCHES "^ds41")
    get_test_property(${_t} LABELS _labels)
    if(NOT _labels)                                   # a bare add_test() has no label yet
      set(_labels ds41)
    elseif(NOT "ds41" IN_LIST _labels)
      list(APPEND _labels ds41)
    endif()
    set_tests_properties(${_t} PROPERTIES LABELS "${_labels}")
    list(APPEND _ds41_labelled ${_t})
  endif()
endforeach()
list(LENGTH _ds41_labelled _ds41_n)
list(LENGTH _ds41_m8_added _ds41_new)
message(STATUS "ds41 ctest: ${_ds41_n} gates labelled ds41; ${_ds41_new} m8-local gate(s) registered here")
if(_ds41_m8_added)
  list(JOIN _ds41_m8_added "; " _txt)
  message(STATUS "ds41 ctest: registered ${_txt}")
endif()
if(_ds41_m8_theirs)
  list(JOIN _ds41_m8_theirs "; " _txt)
  message(STATUS "ds41 ctest: registered by its own sub-task (labels still applied): ${_txt}")
endif()
if(_ds41_m8_skipped)
  list(JOIN _ds41_m8_skipped "; " _txt)
  message(STATUS "ds41 ctest: matched a layer pattern but NOT a gate: ${_txt}")
endif()

# ---- 3. inventory: ds41 gate sources with a main() that ctest does not know -----------------------------------------
# Deliberately informational, not a warning: the pre-m8 harnesses (moe_gold, xf4_path, attn_math, e2e, e2e_numerics,
# numerics_d2/d3) are built by their own tests/ds41_*_build.sh scripts, not by ctest, and sub-7 does not move them.
# The line exists so a NEW gate that silently never reaches ctest is still visible in the configure output.
file(GLOB _ds41_loose CONFIGURE_DEPENDS
     "${CMAKE_CURRENT_SOURCE_DIR}/ds41_*.cpp" "${CMAKE_CURRENT_SOURCE_DIR}/host/ds41_*.cpp"
     "${PROJECT_SOURCE_DIR}/src/arch/ds41/*_test.cpp")
set(_ds41_orphans "")
foreach(_f IN LISTS _ds41_loose)
  file(READ ${_f} _body)
  if(NOT _body MATCHES "(int|void)[ \t\n\r]+main[ \t]*\\(")
    continue()                                        # not a gate
  endif()
  get_filename_component(_base ${_f} NAME)
  string(REGEX REPLACE "\\." "\\\\." _base_re ${_base})
  if(NOT _ds41_ctext MATCHES "${_base_re}")
    get_filename_component(_stem ${_base} NAME_WE)
    string(REGEX REPLACE "^ds41_" "" _stem ${_stem})
    string(REGEX REPLACE "_test$" "" _stem ${_stem})
    string(REPLACE "_" "-" _guess ${_stem})
    get_property(_now DIRECTORY PROPERTY TESTS)
    if(NOT "ds41-${_guess}" IN_LIST _now)
      list(APPEND _ds41_orphans "${_base}")
    endif()
  endif()
endforeach()
if(_ds41_orphans)
  list(JOIN _ds41_orphans "; " _txt)
  message(STATUS "ds41 ctest: ds41 gate sources outside ctest (built by their own tests/ds41_*_build.sh, unchanged by this file): ${_txt}")
endif()
