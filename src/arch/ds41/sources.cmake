# ds41: the engine-side runtime of the converted DeepSeek-V4.1-Flash format (M2/M3). Everything below is HOST code (no SYCL, no device):
#   loader*        converted format -> buffers through a DeviceAllocator, exact host dequant, sha256
#   attn_cpu       the attention ops' CPU path (the host twin of src/kernels/ds41/attn_*.cpp, same phase code); the tests and the golden harness use it
#   runtime_plan   per-card VRAM plan (xenithium-ds41-run --plan)
#   device_weights loader -> typed device views, expert re-pack into the kernels' tile layout
#   expert_pool / pipeline / stage   c220 m7: PP3 x TP2 pipeline (host-RAM expert pool + per-card hot cache, stage hand-off through host buffers, KV per stage, --plan)
# The device code (kernels src/kernels/ds41/*.cpp, forward_ops, forward, device_alloc) is the library xenithium_ds41 in src/CMakeLists.txt: it is
# not part of xenithium_arch, so the production server never links it (the IEEE divide / sqrt flags the fp4 round trip needs stay local).
xenithium_arch_sources(
  HOST   loader.cpp loader_dequant.cpp loader_sha256.cpp attn_cpu.cpp attn_core_fast_cpu.cpp attn_index_fast_cpu.cpp runtime_plan.cpp device_weights.cpp
         expert_pool.cpp pipeline.cpp stage.cpp engram_rows.cpp engram_cache.cpp iq_experts.cpp serve.cpp)
# the CPU path rounds like the reference: no fused multiply-add contraction (the old attn_build.sh used g++ -ffp-contract=off)
set_source_files_properties(${CMAKE_CURRENT_LIST_DIR}/attn_cpu.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off;-Wno-overriding-option")
set_source_files_properties(${CMAKE_CURRENT_LIST_DIR}/attn_core_fast_cpu.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off;-Wno-overriding-option")
set_source_files_properties(${CMAKE_CURRENT_LIST_DIR}/attn_index_fast_cpu.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off;-Wno-overriding-option")
