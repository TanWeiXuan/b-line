# muse: Muse-Glimmer-1.5-30B (text-only): dense causal transformer, gated GQA attention, [Local, Local, Local,
# Global] x 13, RoPE on the local layers only. M1: host reference forward (config, INT4/BF16 checkpoint reader,
# the forward) and its gate tests/test_muse_host.cpp. Device kernels, serving, the perception encoder and the
# DFlash-2 drafter come later.
# Changed in 2026 by nxtlvltech: new arch module (not upstream; see NOTICE, CHANGES.md).
xenithium_arch_sources(HOST config.cpp weights.cpp model.cpp)
