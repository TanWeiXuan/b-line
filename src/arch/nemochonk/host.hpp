#pragma once
#include <cstdint>
namespace xenithium::nemochonk {
void host_moe(const uint8_t *up, const uint8_t *down, const float *latent, const int *ids, const float *weights,
              float *out, int rows = 1);
}
