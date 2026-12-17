// xenithium-ds41-probe: DeepSeek-V4.1 arch module, host only (reads config.json and safetensors HEADERS; opens no card, no
// Level Zero, no SYCL: it links xenithium_model only).
//   xenithium-ds41-probe MODEL_DIR [--roles 0|1]
// Prints the config, the per-layer role table, the shard situation (shards the index names but the directory lacks are
// reported as external: the Engram tensors, shards 47-48), the arch's validate() result and the expected-tensor counts.
// Exit 0 when the checkpoint is what the arch serves (only external Engram tensors missing), 1 otherwise, 2 on usage / error.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <set>
#include <string>

#include "xenithium/arch/deepseek41/arch.hpp"
#include "xenithium/arch/deepseek41/config.hpp"
#include "xenithium/arch/deepseek41/layout.hpp"
#include "xenithium/arch/deepseek41/names.hpp"
#include "xenithium/model/arch.hpp"
#include "xenithium/model/checkpoint.hpp"

namespace fs = std::filesystem;
namespace d41 = xenithium::arch::deepseek41;
namespace m = xenithium::model;

int main(int argc, char **argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: xenithium-ds41-probe MODEL_DIR [--roles 0|1]\n");
    return 2;
  }
  const std::string dir = argv[1];
  bool roles = true;
  for (int i = 2; i + 1 < argc; i += 2)
    if (!std::strcmp(argv[i], "--roles")) roles = std::atoi(argv[i + 1]) != 0;
  try {
    const m::ModelConfig mc = m::ModelConfig::load(dir);
    const auto arch = m::open_arch(mc);
    if (arch->id() != d41::kId) {
      std::fprintf(stderr, "%s: arch is '%s', not deepseek41\n", dir.c_str(), std::string(arch->id()).c_str());
      return 1;
    }
    const d41::Config c = d41::Config::parse(mc);
    std::printf("%s\n\n", arch->describe().c_str());
    const auto rt = d41::role_table(c);
    std::printf("layers: %d (+ %d MTP)\n", c.layers, c.mtp_layers);
    if (roles) std::printf("%s\n", d41::role_table_text(rt).c_str());

    // the shards the index names against the ones on disk
    std::set<std::string> indexed, ondisk;
    std::map<std::string, int> external_by_shard;
    const fs::path idx = fs::path(dir) / "model.safetensors.index.json";
    if (fs::exists(idx)) {
      xenithium::json::Value v;
      std::string err;
      if (xenithium::json::parse(m::read_text_file(idx.string()), v, &err))
        if (const auto *wm = v.get_object("weight_map"))
          for (const auto &kv : wm->obj) {
            indexed.insert(kv.second.str);
            if (!fs::exists(fs::path(dir) / kv.second.str)) ++external_by_shard[kv.second.str];
          }
    }
    for (const auto &e : fs::directory_iterator(dir))
      if (e.path().extension() == ".safetensors") ondisk.insert(e.path().filename().string());
    std::printf("shards on disk: %zu, named by the index: %zu\n", ondisk.size(), indexed.size());
    for (const auto &kv : external_by_shard) std::printf("external shard %s: %d tensors (not on disk)\n", kv.first.c_str(), kv.second);

    const m::Checkpoint ck = m::Checkpoint::open(dir, false);
    std::vector<std::string> warn;
    const auto bad = arch->validate(ck, &warn);
    const auto plan = d41::all_tensors(c, true);
    size_t ext = 0;
    for (const auto &t : plan) ext += t.external;
    std::printf("tensors on disk: %zu; expected: %zu (%zu external)\n", ck.size(), plan.size(), ext);
    for (const auto &w : warn) std::printf("note: %s\n", w.c_str());
    for (size_t i = 0; i < bad.size() && i < 20; ++i) std::printf("problem: %s\n", bad[i].c_str());
    if (bad.size() > 20) std::printf("... %zu more problems\n", bad.size() - 20);
    std::printf("expert blob: int4 g128 %.2f MB, released fp4 %.2f MB; all experts %.1f / %.1f GiB\n", d41::expert_blob_bytes(c, d41::ExpertFormat::x4) / 1e6,
                d41::expert_blob_bytes(c, d41::ExpertFormat::fp4) / 1e6, d41::expert_blob_bytes(c, d41::ExpertFormat::x4) * c.layers * c.n_routed / (1ull << 30),
                d41::expert_blob_bytes(c, d41::ExpertFormat::fp4) * c.layers * c.n_routed / (1ull << 30));
    std::printf("%s\n", bad.empty() ? "RESULT ok" : "RESULT problems");
    return bad.empty() ? 0 : 1;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 2;
  }
}
