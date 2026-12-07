// Xenithium · the decode MoE combine's two- and four-card sums (kernels::MoeWire): the exact host form of both wires
// (fp32 and bf16), shared by the host reference (kernels::moe_ref) and the host gates (tests/test_moe_cpu_host.cpp,
// tests/test_q38_wins_host.cpp). Host only (no SYCL dependency).
//
// fp32 wire (default): each card sends its fp32 partial; TP2 writes bf16(p0 + p1), TP4 writes bf16((p0 + p1) + (p2 + p3)).
// bf16 wire (MoeWire::bf16 / --decode-moe-wire bf16 / XEN_MOE_WIRE_BF16): each card sends bf16(own) packed two per
// mailbox word (element 2i in the low half); TP2 writes bf16(bf16(p0) + bf16(p1)) and TP4 writes
// bf16((bf16(p0) + bf16(p1)) + (bf16(p2) + bf16(p3))) with all adds in fp32 (no reassociation: identical bits across
// WireQuad, owner mailbox, owner copy, host-staged, and prefill PairSplit). A numerics change (KL-gated).
#pragma once

#include <cstdint>
#include <cstring>

namespace xenithium::kernels {

// The mailbox's empty word (kMoeMailEmpty) and the word a bf16 pair goes as when it would equal it (two bf16 quiet
// NaNs: comm/mailbox_esimd.hpp kNanPairWord). moe.cpp checks both against the device constants.
inline constexpr uint32_t kMoeWire16Empty = 0xFFFFFFFFu;
inline constexpr uint32_t kMoeWire16NanWord = 0x7fc07fc0u;

// fp32 -> bf16 bits, round to nearest even (the device's conversion); a NaN stays a quiet NaN of the same sign.
inline uint16_t moe_wire_bf16_bits(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x40u);
  u += 0x7fffu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}
inline float moe_wire_bf16_float(uint16_t b) {
  const uint32_t u = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
inline float moe_wire_bf16_round(float f) { return moe_wire_bf16_float(moe_wire_bf16_bits(f)); }

// The value one card adds for its partial p: p itself on the fp32 wire, bf16(p) on the bf16 wire.
inline float moe_wire_operand(float p, bool wire_bf16) { return wire_bf16 ? moe_wire_bf16_round(p) : p; }

// A row element of the TP2 combine's output (bf16 bits) from the two cards' fp32 partials: the same bits whichever card
// computes it (own / peer swapped).
inline uint16_t moe_pair_sum16(float own, float peer, bool wire_bf16) {
  return moe_wire_bf16_bits(moe_wire_operand(own, wire_bf16) + moe_wire_operand(peer, wire_bf16));
}

// A row element of the TP4 combine's output (bf16 bits) from the four cards' fp32 partials in the exact four-card
// reduction order ((p0 + p1) + (p2 + p3)) (volatile pair sums prevent reassociation under fast-math, matching device
// mail::opaque): identical bits across quad, owner mailbox, owner copy, host-staged, and prefill split.
inline uint16_t moe_quad_sum16(float p0, float p1, float p2, float p3, bool wire_bf16) {
  volatile float lo = moe_wire_operand(p0, wire_bf16) + moe_wire_operand(p1, wire_bf16);
  volatile float hi = moe_wire_operand(p2, wire_bf16) + moe_wire_operand(p3, wire_bf16);
  volatile float sum = static_cast<float>(lo) + static_cast<float>(hi);
  return moe_wire_bf16_bits(static_cast<float>(sum));
}

// The bf16 wire's mailbox word of two values (lo = element 2i, hi = element 2i + 1), as mail_send stores it: a word equal
// to the empty pattern (only two 0xFFFF NaN halves) goes as kMoeWire16NanWord (still two NaNs when unpacked).
inline uint32_t moe_wire16_word(uint16_t lo, uint16_t hi) {
  const uint32_t w = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
  return w == kMoeWire16Empty ? kMoeWire16NanWord : w;
}

}  // namespace xenithium::kernels
