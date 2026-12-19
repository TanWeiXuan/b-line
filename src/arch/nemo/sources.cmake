# nemo: hybrid GDP linear-attention / dense-MQA MoE arch, Mistral-format checkpoint (params.json +
# consolidated-*.safetensors). M1: host reference forward (config, weights + MXFP4, the forward) and the
# host gate tests/test_nemo_host.cpp; the checkpoint's Tekken tokenizer (tekken.cpp) for text prompts.
# Device / serving / the sparse indexer / MTP come in M2.
# Changed in 2026 by nxtlvltech: new arch module (not upstream; see NOTICE, CHANGES.md).
xenithium_arch_sources(HOST config.cpp weights.cpp model.cpp tekken.cpp)
