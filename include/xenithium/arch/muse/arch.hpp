// Xenithium · muse arch: the engine's architecture entry for Muse-Glimmer-1.5-30B (text only).
// Changed in 2026 by nxtlvltech: new file for the GPU/engine path (not upstream; see NOTICE, CHANGES.md).
//
// The engine (loader, inspect, --plan, memory fit) needs an `Arch`: tensor classification, validation, the byte
// budget and the dense placement plan. The weights are the B-Line dense W4 `ct_zp` g32 pack (`muse-text-w4g32`):
// every Linear (embedding and lm_head included) is `weight_packed` I32 [n][k/8] raw codes + `weight_scale` F16
// [n][k/32] + `weight_zero_point` I32 [n/8][k/32]; norms are BF16. The runtime is src/arch/muse/engine_model.cpp.
#pragma once

#include "xenithium/model/arch.hpp"

namespace xenithium::arch::muse {

model::ArchEntry entry();

}  // namespace xenithium::arch::muse
