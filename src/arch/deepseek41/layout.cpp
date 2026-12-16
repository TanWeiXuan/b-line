#include "xenithium/arch/deepseek41/layout.hpp"

namespace xenithium::arch::deepseek41 {

double kv_rows_per_token(const Config &c) {
  double rows = 0;
  for (int l : c.kv_sources) rows += 1.0 / c.compress_ratios[static_cast<size_t>(l)];
  return rows;
}

double index_rows_per_token(const Config &c) {
  double rows = 0;
  for (int l : c.kv_sources)  // key owners = kv sources that index
    if (c.is_index_source(l)) rows += 1.0 / c.compress_ratios[static_cast<size_t>(l)];
  return rows;
}

double kv_row_bytes(const Config &c, KvFormat f) {
  const double n = c.head_dim;
  return f == KvFormat::bf16 ? n * 2 : n * 0.5 + n / 16.0;  // fp4 + one e4m3 scale per 16
}

double index_row_bytes(const Config &c, KvFormat f) {
  const double n = c.index_dim;
  return f == KvFormat::bf16 ? n * 2 : n * 0.5 + n / 32.0;  // fp4 + one e8m0 scale per 32
}

double ring_bytes(const Config &c) { return static_cast<double>(c.layers) * c.window * c.head_dim * 2; }

double compressor_state_bytes(const Config &c) {
  double b = 0;
  for (int l : c.kv_sources) {
    const int r = c.compress_ratios[static_cast<size_t>(l)];
    if (r > 1) b += static_cast<double>(r) * c.head_dim * 4 * 2;
  }
  return b;
}

double kv_bytes_per_token(const Config &c, KvFormat f) { return kv_rows_per_token(c) * kv_row_bytes(c, f) + index_rows_per_token(c) * index_row_bytes(c, f); }

double sequence_bytes(const Config &c, int64_t tokens, KvFormat f) {
  return kv_bytes_per_token(c, f) * static_cast<double>(tokens) + ring_bytes(c) + compressor_state_bytes(c);
}

double expert_blob_bytes(const Config &c, ExpertFormat f) {
  const double weights = 3.0 * c.moe_inter * c.hidden;  // gate + up + down
  switch (f) {
    case ExpertFormat::x4: return weights * 0.5 + weights / 128.0 * 2.0;  // int4 + fp16 scale per 128
    case ExpertFormat::fp4: return weights * 0.5 + weights / 32.0;        // e2m1 + e8m0 per 32
  }
  return 0;
}

double expert_bits_per_weight(const Config &c, ExpertFormat f) { return expert_blob_bytes(c, f) * 8.0 / (3.0 * c.moe_inter * c.hidden); }

}  // namespace xenithium::arch::deepseek41
