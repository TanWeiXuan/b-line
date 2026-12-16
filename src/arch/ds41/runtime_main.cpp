// xenithium-ds41-run: the DeepSeek-V4.1 runtime tool. This build only has the HOST mode: --plan / --dry-run prints the per-card VRAM plan of
// the truncated model (layers 0 + 2 + head, 1 card, the M2 test) and of the full model (40 layers, 6 cards) from the config alone. It links
// xenithium_model only: no Level Zero, no SYCL, no device is opened. The device runner is a separate step (M2 window, needs the owner's OK).
//
//   xenithium-ds41-run --plan [--config DIR] [--only truncated|full] [--ctx N] [--slots N] [--rows N] [--kv bf16|nvfp4]
//                      [--experts card|host] [--mtp] [--card-gib X] [--reserve-gib X]
// --config DIR: a directory with the model's config.json (default: tests/data/ds41 of this checkout). The --ctx / --slots / --kv flags
// apply to the full plan; the truncated plan keeps ctx 4096 x 1 slot unless --ctx / --slots are given too. Exit 0 when both plans fit.
// Our port on Niluthon's Xenithium (Apache-2.0).
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "runtime_plan.hpp"
#include "xenithium/arch/deepseek41/config.hpp"
#include "xenithium/model/config.hpp"

namespace d = xenithium::arch::deepseek41;
namespace r = xenithium::arch::ds41;

#ifndef XENITHIUM_SOURCE_DIR
#define XENITHIUM_SOURCE_DIR "."
#endif

static int usage() {
  std::fprintf(stderr,
               "usage: xenithium-ds41-run --plan|--dry-run [--config DIR] [--only truncated|full] [--ctx N] [--slots N] [--rows N]\n"
               "                          [--kv bf16|nvfp4] [--experts card|host] [--mtp] [--card-gib X] [--reserve-gib X]\n"
               "host only: prints the per-card VRAM plan, opens no device\n");
  return 2;
}

int main(int argc, char **argv) {
  bool plan = false;
  std::string cfg_dir = std::string(XENITHIUM_SOURCE_DIR) + "/tests/data/ds41", only, kv = "bf16", experts;
  long long ctx = 0, slots = 0, rows = 0;
  bool mtp = false;
  double card_gib = 0, reserve_gib = -1;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> const char * { return i + 1 < argc ? argv[++i] : nullptr; };
    if (a == "--plan" || a == "--dry-run") plan = true;
    else if (a == "--mtp") mtp = true;
    else if (a == "--config" || a == "--only" || a == "--ctx" || a == "--slots" || a == "--rows" || a == "--kv" || a == "--experts" || a == "--card-gib" || a == "--reserve-gib") {
      const char *v = next();
      if (!v) return usage();
      if (a == "--config") cfg_dir = v;
      else if (a == "--only") only = v;
      else if (a == "--ctx") ctx = std::atoll(v);
      else if (a == "--slots") slots = std::atoll(v);
      else if (a == "--rows") rows = std::atoll(v);
      else if (a == "--kv") kv = v;
      else if (a == "--experts") experts = v;
      else if (a == "--card-gib") card_gib = std::atof(v);
      else reserve_gib = std::atof(v);
    } else return usage();
  }
  if (!plan) return usage();
  if ((!only.empty() && only != "truncated" && only != "full") || (kv != "bf16" && kv != "nvfp4") || (!experts.empty() && experts != "card" && experts != "host")) return usage();
  try {
    const d::Config c = d::Config::parse(xenithium::model::ModelConfig::load(cfg_dir));
    int rc = 0;
    auto run = [&](r::PlanOptions o, bool full) {
      if (ctx > 0) o.ctx = ctx;
      if (slots > 0) o.slots = static_cast<int>(slots);
      if (rows > 0) o.rows = static_cast<int>(rows);
      if (card_gib > 0) o.card_gib = card_gib;
      if (reserve_gib >= 0) o.reserve_gib = reserve_gib;
      if (!experts.empty()) o.experts = experts == "host" ? r::ExpertHome::host : r::ExpertHome::card;
      o.kv = kv == "nvfp4" ? d::KvFormat::nvfp4 : d::KvFormat::bf16;
      o.mtp = mtp && full;
      const r::Plan p = r::make_plan(c, o);
      std::fputs(r::format_plan(p).c_str(), stdout);
      std::fputc('\n', stdout);
      if (!p.fits) rc = 1;
    };
    if (only.empty() || only == "truncated") run(r::truncated_plan_options(), false);
    if (only.empty() || only == "full") run(r::full_plan_options(c), true);
    return rc;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "xenithium-ds41-run: %s\n", e.what());
    return 2;
  }
}
