// Xenithium · ds41 compact experts (XEN_DS41_IQ): upload of the quantiser's `experts-iq-L??.safetensors` (ggml IQ blocks, see FORMATS.md) into
// device memory as-is (no repack) and the pointer / format tables the IQ kernels (kernels/ds41/iqk.hpp) read. Independent of the Store (which
// knows int4 / xf4 files only): the directory is given by XEN_DS41_IQ_DIR. Our port on Xenithium (Niluthon, Apache-2.0); ggml formats MIT.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "xenithium/arch/ds41/loader.hpp"
#include "ds41/iqk_body.hpp"

namespace xenithium::arch::ds41 {

// What the kernels see: byte pointers per expert and a format code per expert (kIqXs .. kIqM). Same shape as kernels::ds41::IqExpertTable.
struct IqPtrs {
  const uint8_t *const *gu = nullptr;
  const uint8_t *const *dn = nullptr;
  const uint8_t *gu_fmt = nullptr;
  const uint8_t *dn_fmt = nullptr;
};

struct IqExpertSet {
  int layer = 0, count = 0;
  std::vector<Buffer> blobs;  // experts packed back to back, each blob <= blob_bytes (single allocations stay under the driver cap; copies go in <= 1 GiB pieces)
  Buffer table_buf;           // gu[count] | dn[count] pointers, then gu_fmt[count] | dn_fmt[count] bytes
  IqPtrs table;
  int64_t bytes() const;
};

// Format code of a matrix from its row byte length and block count: rowbytes / blocks = 46 / 66 / 50 / 56. -1 when no format matches.
int iq_format_of_row_bytes(int64_t row_bytes, int64_t k);

// layout of one expert in a blob: offsets of gu and dn, 256-byte aligned, and sizes
struct IqExpertLayout {
  int gu_fmt = -1, dn_fmt = -1;
  int64_t gu_off = 0, dn_off = 0, bytes = 0;
};

// Reads `dir`/experts-iq-L<layer>.safetensors (tensors model.language_model.layers.<L>.mlp.experts.<e>.{gate_proj,up_proj,down_proj}.iq_blocks, U8 [N][rowbytes]),
// checks shapes against hidden / inter, uploads through `dst`. Throws with the file and tensor on any problem.
IqExpertSet upload_iq_experts(const std::string &dir, int layer, int n_experts, int hidden, int inter, DeviceAllocator &dst, int64_t blob_bytes = 1ll << 30);

}  // namespace xenithium::arch::ds41
