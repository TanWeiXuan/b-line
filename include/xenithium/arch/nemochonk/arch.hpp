// NemoChonk Nano Preview text checkpoint prepared by scripts/nemochonk/prepare.py.
#pragma once

#include "xenithium/model/arch.hpp"

namespace xenithium::arch::nemochonk {

// This module uses a pinned GGUF tensor index and INT4 expert overlays, not
// SafeTensors. Pass an empty model::Checkpoint to Arch::validate and budget.
model::ArchEntry entry();

}  // namespace xenithium::arch::nemochonk
