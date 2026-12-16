// Xenithium · ds41 CPU routed-expert kernel (XF4, one token row): AVX2 + F16C, bit-identical to the GPU kernels' arithmetic
// (moe_gate_up / moe_down XF4 branches, ref_round, fq_fp8 of the SwiGLU output). Host-only; never touches a device.
// Our port on Xenithium (Niluthon, Apache-2.0); DeepSeek-V4.1 reference (MIT).
#pragma once

#include <cstdint>
#include <memory>
#include <vector>

namespace xenithium::arch::ds41 {

struct CpuExpertJob {
  const uint8_t *slot = nullptr;  // ExpertSlot::make(hidden, inter, ExpertFmt::xf4) layout
  float weight = 0.f;             // route weight
  float *out = nullptr;           // hidden floats (bf16-rounded values)
};

// Byte offsets of the XF4 slot (same up256 rule as ExpertSlot::make): gu_codes = 0.
struct CpuExpertLayout {
  int64_t gu_codes = 0, gu_s8 = 0, dn_codes = 0, dn_s8 = 0, bytes = 0;
};
CpuExpertLayout cpu_expert_layout(int hidden, int inter);

// True when this CPU has AVX2 + F16C + (BMI-free) support needed by the fast path.
bool cpu_experts_supported();

// v8 (all entry points): -1 = the process switch XEN_DS41_XF4_V8 (xf4_v8.hpp), 0 / 1 = forced (tests); on = the slots hold re-laid e8m0 scales.
// Scalar reference, built only from moe_body.hpp / attn_core.hpp functions (the definition of correct).
void cpu_expert_xf4_ref(const uint8_t *slot, int hidden, int inter, float limit, const uint16_t *x_bf16, float weight, float *out, int v8 = -1);

class CpuExpertPool {
 public:
  // cpus: worker i is pinned to cpus[i % size] (sched_setaffinity); empty = no pinning. Throws std::runtime_error without AVX2.
  CpuExpertPool(int hidden, int inter, float limit, int threads, const std::vector<int> &cpus = {}, int v8 = -1);
  ~CpuExpertPool();
  CpuExpertPool(const CpuExpertPool &) = delete;
  CpuExpertPool &operator=(const CpuExpertPool &) = delete;
  // Returns at once; jobs / x (and the slots / outs they point to) must stay valid until wait(). A pending batch is waited first.
  void submit(const uint16_t *x_bf16, const CpuExpertJob *jobs, int n);
  void wait();  // blocks until every submitted job's out is written
  void run(const uint16_t *x_bf16, const CpuExpertJob *jobs, int n) { submit(x_bf16, jobs, n); wait(); }
  int threads() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> p_;
};

}  // namespace xenithium::arch::ds41
