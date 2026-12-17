// Host-only formatting for the qwen38 server's XEN_DEC_PROFILE replay windows.
#pragma once

#include <iomanip>
#include <iterator>
#include <sstream>
#include <string>

namespace xenithium::arch::qwen38 {

// dec_read stamps gate/up and down together.
inline constexpr const char *kDecMoeNames[] = {"router", "route", "experts", "combine + all-reduce"};

// Use the active fabric width, not the capacity of DecProfile's arrays. Keep the TP2 log format.
inline std::string format_decode_stamps(const auto &d, int cards, auto part_name, auto qsa_name) {
  std::string units = "ms per step, card 0";
  for (int c = 1; c < cards; ++c) units += " / " + std::to_string(c);
  units += "):";

  std::ostringstream out;
  out << std::fixed << std::setprecision(3);
  const auto times = [&](const char *name, auto total) {
    out << ' ' << name;
    for (int c = 0; c < cards; ++c) out << (c ? " / " : " ") << total(c) / d.steps;
  };
  const auto stages = [&](const auto &values, auto name) {
    for (int i = 0; i < static_cast<int>(std::size(values[0])); ++i) {
      times(name(i), [&](int c) { return values[c][i]; });
      out << ';';
    }
  };

  out << "decode stamps (" << d.steps << " replayed steps, " << units;
  stages(d.ms, part_name);
  times("span", [&](int c) { return d.span[c]; });
  out << "\ndecode stamps, MoE stages (" << units;
  stages(d.moe, [](int i) { return kDecMoeNames[i]; });
  out << "\ndecode stamps, QSA stages (" << units;
  stages(d.qsa, qsa_name);
  out << '\n';
  return out.str();
}

}  // namespace xenithium::arch::qwen38
