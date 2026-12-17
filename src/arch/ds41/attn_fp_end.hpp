// Xenithium · ds41 attention: end of the contraction scope (see attn_fp.hpp). Only does something in the host emulation build
// (XEN_DS41_ATTN_CONTRACT): puts contract-off back so the rest of the test harness keeps the strict flags. Our port on Xenithium (Niluthon, Apache-2.0).
#if defined(__clang__) && defined(XEN_DS41_ATTN_CONTRACT)
#pragma clang fp contract(off)
#endif
