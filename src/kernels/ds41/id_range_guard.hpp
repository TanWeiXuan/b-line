// Xenithium · ds41: refuses to compile a launch translation unit that assumes SYCL id queries fit in 32 bits.
// icpx's default is -fsycl-id-queries-range=int: a launch whose global range exceeds INT_MAX then throws at run time ("compiled with
// -fsycl-id-queries-range=int, but the range/offset exceeds int"). Several ds41 launches pass 2^31 work-items at the chunk and context
// sizes of the design (tests/host/ds41_launch_sizes.cpp lists them), so every TU that launches a ds41 kernel is built with
// -fsycl-id-queries-range=size_t (src/CMakeLists.txt xenithium_ds41, tests/ds41_e2e_build.sh, tools/ds41_m2/build.sh).
// Include this header (after nothing else that launches) in each such .cpp.
#pragma once

#include <sycl/sycl.hpp>

#if __SYCL_ID_QUERIES_FIT_IN_INT__ || __SYCL_ID_QUERIES_FIT_IN_UINT__
#error "ds41 launches need -fsycl-id-queries-range=size_t (global ranges pass INT_MAX): add it to this target's compile flags"
#endif
