// c765: no multi-item ESIMD kernel of the DeepSeek-1214 code (src/arch/ds41, tools/ds41_serve) may be launched over a plain sycl::range.
// WHY: the DPC++ runtime RANGE-ROUNDS a plain sycl::range launch of >= 1024 items that is not a multiple of 16 (include/sycl/detail/range_rounding.hpp,
// getRoundedRange: MinRange 1024, MinFactor 16, GoodFactor 32) and runs the __pf_kernel_wrapper copy of the kernel. For the TP4 exchange's ESIMD kernels that copy
// gave WRONG DATA (c751 probe step PB: prompt-size gather_multi, every word = want + nseg) and a DEVICE LOSS (c751 probe 1, the 1512-item take). Qwen's wire launches
// every multi-item mailbox kernel over an nd_range (src/kernels/comm/wire.cpp); so does peer_flags.hpp since c765 (esimd_items). This gate reads the sources
// (ctest runs it from the source root) and fails on any ESIMD kernel whose launch is a plain sycl::range other than range<1>(1). A deliberate diagnostic may
// opt out with the marker c765-allow-plain-range on the SYCL_ESIMD_KERNEL line. No SYCL needed.
#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static std::vector<std::string> scan(const std::string &text, const std::string &name) {
  std::vector<std::string> bad;
  size_t pos = 0;
  while ((pos = text.find("SYCL_ESIMD_KERNEL", pos)) != std::string::npos) {
    const size_t here = pos;
    pos += 17;
    const size_t pf = text.rfind("parallel_for", here);
    if (pf == std::string::npos || here - pf > 800) continue;  // not a launch (e.g. a functor's operator() or the macro definition)
    const std::string head = text.substr(pf, here - pf);
    if (head.find("nd_range") != std::string::npos || head.find("nd_item") != std::string::npos) continue;
    if (head.find("range<1>(1)") != std::string::npos) continue;  // a single item is never rounded
    const size_t ls = text.rfind('\n', here), le = text.find('\n', here);
    const std::string line = text.substr(ls == std::string::npos ? 0 : ls + 1, (le == std::string::npos ? text.size() : le) - (ls == std::string::npos ? 0 : ls + 1));
    if (line.find("c765-allow-plain-range") != std::string::npos) continue;
    const size_t lineno = 1 + static_cast<size_t>(std::count(text.begin(), text.begin() + static_cast<std::ptrdiff_t>(here), '\n'));
    bad.push_back(name + ":" + std::to_string(lineno) + ": " + head.substr(0, 120));
  }
  return bad;
}

int main() {
  int fails = 0;
  // 1) the scanner itself: a plain-range ESIMD launch is caught, nd_range / range<1>(1) / the opt-out marker are not
  {
    const std::string t =
        "q.parallel_for<A>(sycl::range<1>(items), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {\n"
        "q.parallel_for<B>(esimd_items(items), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {\n"
        "q.parallel_for<C>(sycl::range<1>(1), [=](sycl::id<1>) SYCL_ESIMD_KERNEL {\n"
        "q.parallel_for<D>(sycl::nd_range<1>(n, 16), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {\n"
        "q.parallel_for<E>(sycl::range<1>(n), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {  // c765-allow-plain-range\n";
    const auto b = scan(t, "self");
    if (b.size() != 1 || b[0].find("parallel_for<A>") == std::string::npos) {
      std::printf("FAIL scanner self-test: %zu hits\n", b.size());
      ++fails;
    }
  }
  // 2) the DeepSeek-1214 sources
  size_t files = 0, launches = 0;
  for (const char *root : {"src/arch/ds41", "tools/ds41_serve"}) {
    if (!fs::exists(root)) {
      std::printf("FAIL %s not found (run from the source root, as ctest does)\n", root);
      ++fails;
      continue;
    }
    for (const auto &e : fs::recursive_directory_iterator(root)) {
      if (!e.is_regular_file()) continue;
      const std::string ext = e.path().extension().string();
      if (ext != ".cpp" && ext != ".hpp" && ext != ".h") continue;
      std::ifstream f(e.path());
      std::stringstream ss;
      ss << f.rdbuf();
      const std::string text = ss.str();
      ++files;
      for (size_t p = 0; (p = text.find("SYCL_ESIMD_KERNEL", p)) != std::string::npos; p += 17) ++launches;
      for (const auto &b : scan(text, e.path().string())) {
        std::printf("FAIL plain sycl::range ESIMD launch (range-rounded at >= 1024 items not a multiple of 16; use px::esimd_items / an nd_range): %s\n", b.c_str());
        ++fails;
      }
    }
  }
  std::printf("ds41-c765-no-rounded-esimd: %zu files, %zu ESIMD kernel markers, %d failures\n", files, launches, fails);
  return fails ? 1 : 0;
}
