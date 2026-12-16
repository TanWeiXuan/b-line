// c673: pure-host unit tests for ds41_1214_core.hpp (no GPU, no SYCL).
#include "ds41_1214_core.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <thread>
#include <vector>

namespace {
int g_pass = 0, g_fail = 0;
void check(bool ok, const char *name) {
  if (ok) {
    ++g_pass;
  } else {
    ++g_fail;
    std::fprintf(stderr, "FAIL: %s\n", name);
  }
}
}  // namespace

int main() {
  using namespace c673;

  // 1. Greedy sampling + top5 + nonfinite detection
  {
    std::vector<float> lg(100, -5.0f);
    lg[42] = 10.5f;
    lg[7] = 9.0f;
    lg[99] = 8.5f;
    lg[3] = 8.0f;
    lg[50] = 7.5f;
    lg[1] = NAN;
    std::mt19937_64 rng(123);
    auto r = sample_next_token(lg, 0.0, 1.0, rng);
    check(r.token == 42, "greedy picks argmax");
    check(r.nonfinite == 1, "detects 1 NaN");
    check(r.top5.size() == 5 && r.top5[0].id == 42 && r.top5[1].id == 7 && r.top5[2].id == 99, "top5 sorted");
  }

  // 2. Sampled top-p determinism & distribution
  {
    std::vector<float> lg(50, -10.0f);
    lg[10] = 5.0f;
    lg[20] = 4.9f;
    lg[30] = 0.0f;
    std::mt19937_64 r1(42), r2(42);
    auto a = sample_next_token(lg, 0.6, 0.95, r1);
    auto b = sample_next_token(lg, 0.6, 0.95, r2);
    check(a.token == b.token, "seeded top-p deterministic");
    int c10 = 0, c20 = 0, cother = 0;
    std::mt19937_64 r3(777);
    for (int i = 0; i < 400; ++i) {
      int t = sample_next_token(lg, 0.6, 0.9, r3).token;
      if (t == 10) ++c10;
      else if (t == 20) ++c20;
      else ++cother;
    }
    check(c10 > 100 && c20 > 100 && cother == 0, "top-p concentrates on top-2 nuclei");
  }

  // 3. HTTP request parser
  {
    HttpRequest req;
    check(parse_http_request("GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n", req) == 1, "parse GET /health");
    check(req.method == "GET" && req.path == "/health" && req.body.empty(), "GET fields");

    std::string body = "{\"prompt_ids\":[0,1,2]}";
    std::string raw = "POST /v1/generate?x=1 HTTP/1.1\r\nContent-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
    check(parse_http_request(raw.substr(0, raw.size() - 3), req) == 0, "partial POST waits");
    check(parse_http_request(raw, req) == 1, "complete POST parses");
    check(req.method == "POST" && req.path == "/v1/generate" && req.body == body, "POST fields");

    check(parse_http_request("POST /v1/generate HTTP/1.1\r\nContent-Length: 999999999\r\n\r\n", req) == -1, "oversized body rejected");
    auto resp = build_http_response(200, "OK", "{\"ok\":true}");
    check(resp.find("HTTP/1.1 200 OK\r\n") == 0 && resp.find("Content-Length: 11\r\n") != std::string::npos, "HTTP response build");
  }

  // 4. 4-stage pipelined concurrent queue test (4 users x 6 tokens across 4 mock stages)
  {
    struct Pkt {
      int user = 0;
      int step = 0;
      int val = 0;
    };
    StageQueue<Pkt> q[4];
    std::vector<std::vector<int>> got(4);
    std::atomic<int> active{4};
    auto t0 = std::chrono::steady_clock::now();
    std::vector<std::thread> th;
    for (int s = 0; s < 4; ++s) {
      th.emplace_back([&, s] {
        Pkt p;
        while (q[s].pop(p)) {
          std::this_thread::sleep_for(std::chrono::milliseconds(5));
          p.val = p.val * 3 + (s + 1);
          if (s < 3) {
            q[s + 1].push(std::move(p));
          } else {
            got[static_cast<size_t>(p.user)].push_back(p.val);
            if (++p.step < 6) {
              q[0].push(std::move(p));
            } else if (active.fetch_sub(1) == 1) {
              for (int k = 0; k < 4; ++k) q[k].close();
            }
          }
        }
      });
    }
    for (int u = 0; u < 4; ++u) q[0].push(Pkt{u, 0, u + 1});
    for (auto &t : th) t.join();
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    // Serial would be 4 users * 6 tokens * 4 stages * 5 ms = 480 ms; 4-stage pipe should be ~140-260 ms (< 360 ms).
    check(ms < 360.0, "4-stage pipeline overlaps stages concurrently");
    bool seq_ok = true;
    for (int u = 0; u < 4; ++u) {
      int v = u + 1;
      if (got[static_cast<size_t>(u)].size() != 6) seq_ok = false;
      for (int st = 0; st < 6 && seq_ok; ++st) {
        for (int s = 0; s < 4; ++s) v = v * 3 + (s + 1);
        if (got[static_cast<size_t>(u)][static_cast<size_t>(st)] != v) seq_ok = false;
      }
    }
    check(seq_ok, "4-stage pipeline outputs exact per-user sequence");
  }

  // 5. HOLD stub check
  {
    namespace fs = std::filesystem;
    const std::string td = "/tmp/c673-selftest-stub";
    fs::create_directories(td);
    const std::string good = td + "/good.sh";
    const std::string bad = td + "/bad.sh";
    {
      std::ofstream f(good);
      f << "#!/bin/bash\n# HELD by Claude\necho HELD >> /tmp/x\nexit 1\n";
    }
    {
      std::ofstream f(bad);
      f << "#!/bin/bash\n# HELD comment\nDS41_CONFIG=foo\nsetsid foo &\nexit 1\n";
    }
    std::string why;
    check(check_hold_stub_file(good, why), "valid HOLD stub accepted");
    check(!check_hold_stub_file(bad, why), "active start script rejected");
    check(!check_hold_stub_file(td + "/missing.sh", why), "missing HOLD stub rejected");
    fs::remove_all(td);
  }

  // 6. Memory readers
  check(proc_rss_gib() > 0.0, "proc_rss_gib positive");
  check(meminfo_avail_gib() > 0.0, "meminfo_avail_gib positive");

  std::printf("c673_selftest: %d pass, %d fail\n", g_pass, g_fail);
  return g_fail == 0 ? 0 : 1;
}
