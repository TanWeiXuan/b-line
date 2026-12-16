// xenithium-ds41-pipe: the host-only planner of the 3-stage pipeline (PP3 x TP2, FULL-PLAN layout L3). Nothing here opens a device.
//
//   xenithium-ds41-pipe --plan [--config DIR] [--stages N] [--tp N] [--split a,b,c] [--layer-cost FILE] [--ctx N] [--slots N] [--rows N]
//                       [--kv bf16|nvfp4] [--experts int4|xf4] [--card-gib X] [--reserve-gib X] [--lru X] [--link-gbs X] [--hit-exp X]
//                       [--host-gib X] [--users N]
// Prints per-card VRAM, the host RAM of the pinned expert pool, the expected PCIe bytes per token and the link-only speed estimate.
// --split: first layer of every stage; --layer-cost: one number per line per layer (measured ms), the split then balances the cost.
// Exit 0 when the plan fits. Our port on Niluthon's Xenithium (Apache-2.0).
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>

#include "pipeline.hpp"
#include "xenithium/model/config.hpp"

namespace d = xenithium::arch::deepseek41;
namespace r = xenithium::arch::ds41;

#ifndef XENITHIUM_SOURCE_DIR
#define XENITHIUM_SOURCE_DIR "."
#endif

static int usage() {
  std::fprintf(stderr,
               "usage: xenithium-ds41-pipe --plan [--config DIR] [--stages N] [--tp N] [--split a,b,c] [--layer-cost FILE] [--ctx N] [--slots N] [--rows N]\n"
               "                           [--kv bf16|nvfp4] [--experts int4|xf4] [--card-gib X] [--reserve-gib X] [--lru X] [--link-gbs X] [--hit-exp X]\n"
               "                           [--host-gib X] [--users N]\n"
               "host only: prints the pipeline plan, opens no device\n");
  return 2;
}

int main(int argc, char **argv) {
  bool plan = false;
  std::string cfg_dir = std::string(XENITHIUM_SOURCE_DIR) + "/tests/data/ds41", split, costf, kv = "bf16", ex = "int4";
  r::PipePlanOptions o;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--plan" || a == "--dry-run") {
      plan = true;
      continue;
    }
    if (i + 1 >= argc) return usage();
    const std::string v = argv[++i];
    if (a == "--config") cfg_dir = v;
    else if (a == "--stages") o.pipe.stages = std::atoi(v.c_str());
    else if (a == "--tp") o.pipe.tp = std::atoi(v.c_str());
    else if (a == "--split") split = v;
    else if (a == "--layer-cost") costf = v;
    else if (a == "--ctx") o.ctx = std::atoll(v.c_str());
    else if (a == "--slots") o.slots = std::atoi(v.c_str());
    else if (a == "--rows") o.rows = std::atoi(v.c_str());
    else if (a == "--kv") kv = v;
    else if (a == "--experts") ex = v;
    else if (a == "--card-gib") o.card_gib = std::atof(v.c_str());
    else if (a == "--reserve-gib") o.reserve_gib = std::atof(v.c_str());
    else if (a == "--lru") o.lru_fraction = std::atof(v.c_str());
    else if (a == "--link-gbs") o.link_gbs = std::atof(v.c_str());
    else if (a == "--hit-exp") o.hit_exponent = std::atof(v.c_str());
    else if (a == "--host-gib") o.host_gib = std::atof(v.c_str());
    else if (a == "--users") o.users = std::atoi(v.c_str());
    else return usage();
  }
  if (!plan || (kv != "bf16" && kv != "nvfp4") || !r::parse_expert_fmt(ex, o.experts)) return usage();
  o.kv = kv == "nvfp4" ? d::KvFormat::nvfp4 : d::KvFormat::bf16;
  try {
    if (!split.empty()) {
      std::stringstream ss(split);
      std::string t;
      while (std::getline(ss, t, ',')) o.pipe.first_layers.push_back(std::atoi(t.c_str()));
      o.pipe.stages = static_cast<int>(o.pipe.first_layers.size());
    }
    if (!costf.empty()) {
      std::ifstream f(costf);
      if (!f) throw std::runtime_error("cannot read " + costf);
      double x;
      while (f >> x) o.pipe.layer_cost.push_back(x);
    }
    const d::Config c = d::Config::parse(xenithium::model::ModelConfig::load(cfg_dir));
    const r::PipePlan p = r::make_pipe_plan(c, o);
    std::fputs(r::format_pipe_plan(p).c_str(), stdout);
    return p.fits ? 0 : 1;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "xenithium-ds41-pipe: %s\n", e.what());
    return 2;
  }
}
