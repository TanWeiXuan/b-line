// Xenithium · muse arch: the serving backend entry (the engine's Muse-Glimmer-1.5-30B runtime on one B70 card).
// Changed in 2026 by nxtlvltech: new file for the GPU/engine path (not upstream; see NOTICE, CHANGES.md).
#pragma once

#include "xenithium/serve/backend.hpp"

namespace xenithium::arch::muse {

serve::BackendEntry serve_entry();

}  // namespace xenithium::arch::muse
