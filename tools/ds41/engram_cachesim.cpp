// Xenithium · ds41 Engram row-stream study (c761; tools/ds41, NOT a ctest gate). CPU only, no tables, no device.
// The Engram row ids depend on the token ids only (engram_flow.hpp HashState: 3 n-gram sizes x 8 heads per layer), so the ordered row stream of a
// conversation is computed here from its tokens with the server's own HashState, then:
//   * sparsity: lookups, distinct rows (per layer, per n-gram size), the compulsory floor (a first touch always misses), top-K coverage;
//   * the cache the server runs (engram_cache.hpp SetTable: LFU with set-local aging) at budgets in GiB, beside a set-associative LRU of the same shape
//     and the page cache today's buffered path relies on (LRU of 4 KiB pages, a row = its weight page(s) + its scale page).
// Input: --tok files of records [int32 n][n x int32 token ids] (c761 sim/tokenize_sets.py) or --stream files of uint32 log words (XEN_DS41_ENGRAM_LOG).
// Build (PC): g++ -std=c++20 -O2 -pthread -I include -I src -I src/arch/ds41 tools/ds41/engram_cachesim.cpp src/arch/ds41/engram_cache.cpp
//             src/arch/ds41/engram_rows.cpp src/model/row_reader.cpp src/util/json.cpp src/arch/deepseek41/ref_engram.cpp -o engram_cachesim
// Our port on Niluthon's Xenithium (Apache-2.0).
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "engram_cache.hpp"

namespace E = xenithium::ds41::engram;

namespace {

std::vector<std::vector<int32_t>> read_tok(const std::string &p) {
  std::ifstream f(p, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + p);
  std::vector<std::vector<int32_t>> out;
  int32_t n = 0;
  while (f.read(reinterpret_cast<char *>(&n), 4)) {
    if (n < 0 || n > (1 << 24)) throw std::runtime_error("bad record length in " + p);
    std::vector<int32_t> v(static_cast<size_t>(n));
    if (n && !f.read(reinterpret_cast<char *>(v.data()), static_cast<std::streamsize>(n) * 4)) throw std::runtime_error("short record in " + p);
    out.push_back(std::move(v));
  }
  return out;
}

std::vector<uint32_t> read_stream(const std::string &p) {
  std::ifstream f(p, std::ios::binary | std::ios::ate);
  if (!f) throw std::runtime_error("cannot open " + p);
  const auto sz = static_cast<size_t>(f.tellg());
  std::vector<uint32_t> v(sz / 4);
  f.seekg(0);
  f.read(reinterpret_cast<char *>(v.data()), static_cast<std::streamsize>(v.size() * 4));
  return v;
}

// set-associative LRU of the same shape (reference policy)
struct Lru {
  uint64_t sets = 0;
  int ways = 0;
  std::vector<uint64_t> keys;
  std::vector<uint32_t> stamp;
  uint32_t clock = 0;
  Lru(uint64_t rows, int w) : sets(rows / static_cast<uint64_t>(w)), ways(w), keys(sets * static_cast<uint64_t>(w), 0), stamp(sets * static_cast<uint64_t>(w), 0) {}
  bool access(uint64_t key) {
    const uint64_t set = static_cast<uint64_t>((static_cast<unsigned __int128>(E::SetTable::mix(key)) * sets) >> 64), b = set * static_cast<uint64_t>(ways);
    ++clock;
    for (int i = 0; i < ways; ++i)
      if (keys[b + static_cast<uint64_t>(i)] == key) {
        stamp[b + static_cast<uint64_t>(i)] = clock;
        return true;
      }
    uint64_t victim = b;
    for (int i = 0; i < ways; ++i) {
      const uint64_t s = b + static_cast<uint64_t>(i);
      if (keys[s] == 0) {
        victim = s;
        break;
      }
      if (stamp[s] < stamp[victim]) victim = s;
    }
    keys[victim] = key;
    stamp[victim] = clock;
    return false;
  }
};

// the server's policy (SetTable) without data
struct Lfua {
  E::SetTable t;
  Lfua(uint64_t rows, int w, int age) : t(rows, w, age) {}
  bool access(uint64_t key) {
    const uint64_t set = t.set_of(key);
    t.tick(set);
    const int64_t at = t.find(set, key);
    if (at >= 0) {
      t.hit(static_cast<uint64_t>(at));
      return true;
    }
    t.fill(static_cast<uint64_t>(t.victim(set)), key);
    return false;
  }
};

struct Geo {  // where a row's bytes sit in the table files (page cache model)
  uint64_t w_off[4] = {}, s_off[4] = {};
};

}  // namespace

int main(int argc, char **argv) {
  std::string json, out_stream;
  std::vector<std::string> toks, streams;
  std::vector<double> budgets{0.125, 0.25, 0.5, 1, 2, 4, 8, 16, 32};
  std::vector<int> ages{0};
  int ways = 16, threads = 8;
  bool lru = true, pagecache = true;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto need = [&]() -> std::string {
      if (i + 1 >= argc) throw std::runtime_error(a + " needs a value");
      return argv[++i];
    };
    auto list = [](const std::string &s) {
      std::vector<double> v;
      size_t p = 0;
      while (p < s.size()) {
        size_t q = s.find(',', p);
        if (q == std::string::npos) q = s.size();
        v.push_back(std::stod(s.substr(p, q - p)));
        p = q + 1;
      }
      return v;
    };
    if (a == "--json") json = need();
    else if (a == "--tok") toks.push_back(need());
    else if (a == "--stream") streams.push_back(need());
    else if (a == "--out-stream") out_stream = need();
    else if (a == "--budgets") budgets = list(need());
    else if (a == "--ages") {
      ages.clear();
      for (double x : list(need())) ages.push_back(static_cast<int>(x));
    } else if (a == "--ways") ways = std::stoi(need());
    else if (a == "--threads") threads = std::stoi(need());
    else if (a == "--no-lru") lru = false;
    else if (a == "--no-pagecache") pagecache = false;
    else {
      std::fprintf(stderr, "usage: %s --json engram.json (--tok f.tok | --stream f.u32)... [--budgets GiB,..] [--ways 16] [--ages 0,64,..] [--out-stream f]\n", argv[0]);
      return 2;
    }
  }
  if (json.empty()) {
    std::fprintf(stderr, "--json is required\n");
    return 2;
  }
  const E::Plan plan = E::Plan::load(json);
  const E::Geometry g{};
  const int cols = g.cols(), nl = static_cast<int>(plan.layers.size());
  Geo geo;
  for (int l = 0; l < nl && l < 4; ++l) {
    geo.w_off[l] = plan.files[static_cast<size_t>(l)].w_off;
    geo.s_off[l] = plan.files[static_cast<size_t>(l)].s_off;
  }

  // 1. the ordered row stream: per token, layer slot 0's 24 rows then slot 1's (the forward's order)
  std::vector<uint32_t> st;
  uint64_t tokens = 0, seqs = 0;
  for (const std::string &p : toks) {
    const auto recs = read_tok(p);
    for (const auto &r : recs) {
      if (r.empty()) continue;
      E::HashState hs(g, plan.layers, plan.primes, plan.multipliers, plan.pad, plan.token_map);
      hs.push_tokens(r.data(), static_cast<int>(r.size()));
      std::vector<std::vector<int64_t>> ids(static_cast<size_t>(nl), std::vector<int64_t>(r.size() * static_cast<size_t>(cols)));
      for (int l = 0; l < nl; ++l) hs.ids(plan.layers[static_cast<size_t>(l)], 0, static_cast<int>(r.size()), ids[static_cast<size_t>(l)].data());
      for (size_t t = 0; t < r.size(); ++t)
        for (int l = 0; l < nl; ++l)
          for (int c = 0; c < cols; ++c) st.push_back(E::log_word(l, ids[static_cast<size_t>(l)][t * static_cast<size_t>(cols) + static_cast<size_t>(c)]));
      tokens += r.size();
      ++seqs;
    }
  }
  for (const std::string &p : streams) {
    const auto v = read_stream(p);
    st.insert(st.end(), v.begin(), v.end());
  }
  if (!out_stream.empty()) {
    FILE *f = std::fopen(out_stream.c_str(), "wb");
    if (!f) throw std::runtime_error("cannot write " + out_stream);
    std::fwrite(st.data(), 4, st.size(), f);
    std::fclose(f);
  }
  const uint64_t N = st.size();
  std::printf("stream: %llu sequences, %llu tokens, %llu row lookups (%d layers x %d)\n", static_cast<unsigned long long>(seqs),
              static_cast<unsigned long long>(tokens), static_cast<unsigned long long>(N), nl, cols);
  if (N == 0) return 1;

  // 2. sparsity
  {
    std::vector<uint32_t> s = st;
    std::sort(s.begin(), s.end());
    std::vector<uint32_t> cnt;
    uint64_t distinct_l[4] = {};
    for (size_t i = 0; i < s.size();) {
      size_t j = i;
      while (j < s.size() && s[j] == s[i]) ++j;
      cnt.push_back(static_cast<uint32_t>(j - i));
      ++distinct_l[s[i] >> 30];
      i = j;
    }
    const uint64_t D = cnt.size();
    std::printf("distinct rows: %llu (%.3f%% of the %lld table rows)", static_cast<unsigned long long>(D),
                100.0 * static_cast<double>(D) / static_cast<double>(plan.rows[0] + (nl > 1 ? plan.rows[1] : 0)), static_cast<long long>(plan.rows[0] + (nl > 1 ? plan.rows[1] : 0)));
    for (int l = 0; l < nl; ++l) std::printf(" | layer %d: %llu (%.3f%%)", plan.layers[static_cast<size_t>(l)], static_cast<unsigned long long>(distinct_l[l]), 100.0 * static_cast<double>(distinct_l[l]) / static_cast<double>(plan.rows[static_cast<size_t>(l)]));
    std::printf("\ncompulsory floor: first touches = %.2f%% of lookups -> no cache can hit more than %.2f%% of this stream (from cold)\n",
                100.0 * static_cast<double>(D) / static_cast<double>(N), 100.0 - 100.0 * static_cast<double>(D) / static_cast<double>(N));
    std::sort(cnt.begin(), cnt.end(), std::greater<>());
    std::printf("coverage (share of lookups the K most-hit rows serve):");
    uint64_t acc = 0;
    size_t k = 0;
    for (uint64_t K : {uint64_t{1000}, uint64_t{10000}, uint64_t{100000}, uint64_t{1000000}, uint64_t{4000000}, uint64_t{16000000}, uint64_t{64000000}}) {
      for (; k < std::min<uint64_t>(K, D); ++k) acc += cnt[k];
      std::printf(" top %llu %.1f%% (%.2f GB) |", static_cast<unsigned long long>(K), 100.0 * static_cast<double>(acc) / static_cast<double>(N), static_cast<double>(std::min<uint64_t>(K, D)) * 264e-9);
    }
    std::printf("\n");
    // per n-gram size: column c of a token = (size - 2) * 8 + head
    for (int ord = 0; ord < (cols / g.heads); ++ord) {
      std::vector<uint32_t> o;
      for (size_t i = 0; i < st.size(); ++i)
        if (static_cast<int>(i % static_cast<size_t>(cols)) / g.heads == ord) o.push_back(st[i]);
      if (!streams.empty() && toks.empty()) break;  // a log stream is not token-aligned per column when n differs; skip
      std::sort(o.begin(), o.end());
      const uint64_t d = static_cast<uint64_t>(std::unique(o.begin(), o.end()) - o.begin());
      std::printf("  %d-gram rows: %llu lookups, %llu distinct (first touches %.2f%%)\n", ord + 2, static_cast<unsigned long long>(o.size()),
                  static_cast<unsigned long long>(d), o.empty() ? 0.0 : 100.0 * static_cast<double>(d) / static_cast<double>(o.size()));
    }
    std::fflush(stdout);
  }

  // 3. caches
  struct Job {
    std::string what;
    double gib;
    int age;
    uint64_t hits = 0;
    uint64_t rows = 0;
  };
  std::vector<Job> jobs;
  for (double b : budgets) {
    for (int a : ages) jobs.push_back({"lfu-aging", b, a});
    if (lru) jobs.push_back({"lru", b, 0});
    if (pagecache) jobs.push_back({"pagecache-lru", b, 0});
  }
  std::mutex mu;
  size_t next = 0;
  auto run = [&] {
    for (;;) {
      size_t j;
      {
        std::lock_guard<std::mutex> lk(mu);
        if (next >= jobs.size()) return;
        j = next++;
      }
      Job &J = jobs[j];
      const uint64_t bytes = static_cast<uint64_t>(J.gib * 1073741824.0);
      if (J.what == "pagecache-lru") {  // 4 KiB pages, 8 B of key per page (the kernel's own overhead not counted)
        const uint64_t pages = bytes / 4096;
        J.rows = pages;
        if (pages < 16) continue;
        Lru c(pages, 16);
        for (uint32_t w : st) {
          const int l = static_cast<int>(w >> 30);
          const uint64_t id = w & ((1u << 30) - 1);
          const uint64_t wo = geo.w_off[l] + id * 256, so = geo.s_off[l] + id * 8;
          bool h = c.access((static_cast<uint64_t>(l + 1) << 40) | (wo >> 12));
          if ((wo >> 12) != ((wo + 255) >> 12)) h = c.access((static_cast<uint64_t>(l + 1) << 40) | ((wo + 255) >> 12)) && h;
          h = c.access((static_cast<uint64_t>(l + 1) << 40) | (so >> 12)) && h;
          J.hits += h;
        }
        continue;
      }
      const uint64_t rows = bytes / (264 + E::SetTable::kMetaBytes);
      J.rows = rows;
      if (rows < static_cast<uint64_t>(ways)) continue;
      if (J.what == "lru") {
        Lru c(rows, ways);
        for (uint32_t w : st) J.hits += c.access(E::row_key(static_cast<int>(w >> 30), w & ((1u << 30) - 1)));
      } else {
        Lfua c(rows, ways, J.age);
        for (uint32_t w : st) J.hits += c.access(E::row_key(static_cast<int>(w >> 30), w & ((1u << 30) - 1)));
      }
    }
  };
  std::vector<std::thread> th;
  for (int t = 0; t < std::max(1, threads); ++t) th.emplace_back(run);
  for (auto &t : th) t.join();
  std::printf("\n| policy | age | budget GiB | rows (or pages) | hit %% of lookups | miss rows / token |\n|---|---:|---:|---:|---:|---:|\n");
  for (const Job &J : jobs)
    std::printf("| %s | %d | %.3f | %llu | %.2f | %.2f |\n", J.what.c_str(), J.age, J.gib, static_cast<unsigned long long>(J.rows),
                100.0 * static_cast<double>(J.hits) / static_cast<double>(N), tokens ? static_cast<double>(N - J.hits) / static_cast<double>(tokens) : 0.0);
  return 0;
}
