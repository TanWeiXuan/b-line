#include "../src/arch/nemochonk/host.hpp"
#include "../src/arch/nemochonk/mtp_experts.hpp"
#include "../src/arch/nemochonk/layer.hpp"
#include "../src/arch/nemochonk/selection.hpp"
#include "../src/arch/nemochonk/staging.hpp"
#include <limits>
#include <chrono>
#include <cmath>
#include <iostream>
#include <vector>
#include <random>

using namespace xenithium::nemochonk;

static void check_picks(Layer &l) {
  constexpr int width = 131072, rows = 4;
  std::vector<float> scores(rows * width, -5.f);
  scores[5] = scores[6] = 3.f;                         // tie in one work-group
  scores[width + 12] = scores[width + 600] = 4.f;     // tie across groups
  scores[2 * width + 7] = 6.f;
  scores[2 * width + 7 + 65536] = 6.0001f;             // same thread, distinct FP32 values
  scores[3 * width + 17] = std::numeric_limits<float>::quiet_NaN();
  auto *x = l.alloc<float>(scores.size());
  auto *scratch = l.alloc<int>(rows * width / 256);
  auto *out = l.alloc<Winner>(rows);
  l.q.memcpy(x, scores.data(), scores.size() * sizeof(float));
  Winner got[rows];
  for (int n = 1; n <= rows; ++n) {
    pick_rows(l, x, n, width, scratch, out, true);
    l.q.memcpy(got, out, n * sizeof(Winner)).wait_and_throw();
    if (got[0].id != 5 || got[0].second != 3.f ||
        (n >= 2 && (got[1].id != 12 || got[1].second != 4.f)) ||
        (n >= 3 && (got[2].id != 65543 || got[2].score != 6.0001f || got[2].second != 6.f)) ||
        (n >= 4 && got[3].id != -1))
      throw std::runtime_error("batched vocabulary picks");
  }
  auto merged = merge_winners(got[0], got[2], width);
  if (merged.id != width + 65543 || merged.second != 6.f ||
      merge_winners(got[0], got[0], width).id != 5 || merge_winners(got[3], got[0], width).id != -1)
    throw std::runtime_error("TP head pick");
  scores[0] = std::numeric_limits<float>::infinity();
  l.q.memcpy(x, scores.data(), 256 * sizeof(float));
  pick_rows(l, x, 1, 256, scratch, out);
  l.q.memcpy(got, out, sizeof(Winner)).wait_and_throw();
  if (got[0].id != -1)
    throw std::runtime_error("non-finite shortlist score");
}

int main() try {
  sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
  Layer layer(q, 41, 1);
  check_picks(layer);
  // Only access the first ten experts, deliberately vary both planes, the
  // exponents, the router order and the up/down input strides.
  std::vector<uint8_t> source(2 * 10 * 4096 * 408);
  std::mt19937 rng(42);
  for (size_t i = 0; i < source.size(); i += 17) {
    source[i] = 116 + rng() % 7;
    for (int j = 1; j <= 16; ++j)
      source[i + j] = rng();
  }
  const auto bytes = source.size() / 2;
  auto *data = layer.alloc<uint8_t>(source.size());
  q.memcpy(data, source.data(), source.size()).wait_and_throw();
  MtpExperts gpu{data, data + bytes, layer.alloc<float>(10 * 4096), layer.alloc<float>(10 * 768)};
  int ids[10] = {7, 6, 8, 5, 2, 3, 9, 4, 1, 0};
  float weights[10] = {0.15f, 0.8f, 0.1f, 0.7f, 0.03f, 0.04f, 0.4f, 0.05f, 0.7f, 0.2f};
  float input[768], ref[768], got[768];
  auto *x = layer.alloc<float>(768), *out = layer.alloc<float>(768);
  auto *routes = layer.alloc<int>(10);
  auto *mass = layer.alloc<float>(10);
  q.memcpy(routes, ids, sizeof(ids));
  q.memcpy(mass, weights, sizeof(weights));
  for (int t = 0; t < 4; ++t) {
    for (auto &v : input)
      v = t ? (int(rng() % 2001) - 1000) * 0.0001f : 0;
    host_moe(source.data(), source.data() + bytes, input, ids, weights, ref, 1);
    q.memcpy(x, input, sizeof(input));
    gpu.step(q, x, routes, mass, out);
    q.memcpy(got, out, sizeof(got)).wait_and_throw();
    double diff = 0, norm = 0;
    for (int j = 0; j < 768; ++j) {
      double d = got[j] - ref[j];
      diff += d * d;
      norm += double(ref[j]) * ref[j];
    }
    std::cout << "case " << t << " relative L2 " << (norm ? std::sqrt(diff / norm) : diff) << std::endl;
    if (!(diff <= norm * 1e-10))
      throw std::runtime_error("MXFP4 mismatch");
  }
  // Force two slab reuses and a one-expert tail on the same input.
  layer.tensors["ffn_up_exps.weight"] = {source.data(), bytes, 768, 4096, 10};
  layer.tensors["ffn_down_exps.weight"] = {source.data() + bytes, bytes, 4096, 768, 10};
  StagingSlabs<3, 10> stage(q, 1);
  int host_ids[10];
  float staged[768];
  for (int repeat = 0; repeat < 2; ++repeat) {
    stage.run(layer, routes, host_ids, x, mass, out, 1);
    q.memcpy(staged, out, sizeof(staged)).wait_and_throw();
    if (!std::equal(staged, staged + 768, got))
      throw std::runtime_error("staged MXFP4 differs from resident projection");
  }
  // Three experts per slab, 353 routes per expert. This crosses
  // the 128-tile hidden workspace boundary, with partial tiles and
  // different row inputs, as well as a one-expert slab at the end.
  constexpr int rows = 353;
  std::vector<int> many(rows * 10), back(rows * 10);
  std::vector<float> xs(rows * 768), ws(rows * 10), ys(rows * 768);
  float other[768];
  for (int i = 0; i < rows; ++i) {
    for (int j = 0; j < 10; ++j) {
      many[i * 10 + j] = ids[(j + i % 2) % 10];
      ws[i * 10 + j] = weights[j];
    }
    for (int j = 0; j < 768; ++j)
      xs[i * 768 + j] = i % 2 ? -input[j] : input[j];
  }
  q.memcpy(x, xs.data() + 768, sizeof(input));
  q.memcpy(routes, many.data() + 10, sizeof(ids));
  gpu.step(q, x, routes, mass, out);
  q.memcpy(other, out, sizeof(other)).wait_and_throw();
  auto *xx = layer.alloc<float>(xs.size()), *ww = layer.alloc<float>(ws.size()), *yy = layer.alloc<float>(ys.size());
  auto *ii = layer.alloc<int>(many.size());
  q.memcpy(xx, xs.data(), xs.size() * sizeof(float));
  q.memcpy(ii, many.data(), many.size() * sizeof(int));
  q.memcpy(ww, ws.data(), ws.size() * sizeof(float));
  StagingSlabs<3, 10> wide(q, rows);
  wide.run(layer, ii, back.data(), xx, ww, yy, rows);
  q.memcpy(ys.data(), yy, ys.size() * sizeof(float)).wait_and_throw();
  for (int i = 0; i < rows; ++i) {
    const float *expected = i % 2 ? other : got;
    if (!std::equal(expected, expected + 768, ys.data() + i * 768))
      throw std::runtime_error("grouped staging mismatch");
  }
  // Partial and full hits must preserve the exact uncached GPU result,
  // including a hit list longer than a slab and the wave workspace.
  using TestStage = StagingSlabs<3, 10>;
  auto expected = ys;
  for (int keep : {3, 10}) {
    TestStage::Cache cache(layer, rows, keep);
    for (int pass = 0; pass < 2; ++pass) {
      PrefillTrace trace;
      TraceScope scope(&trace);
      q.memset(yy, 0xff, ys.size() * sizeof(float));
      wide.run(layer, ii, back.data(), xx, ww, yy, rows, &cache);
      q.memcpy(ys.data(), yy, ys.size() * sizeof(float)).wait_and_throw();
      int hits = pass ? keep : 0;
      if (ys != expected || trace.hits != hits || trace.uploads != 10 - hits ||
          trace.fills != (pass ? 0 : keep) || trace.hit_routes != hits * rows)
        throw std::runtime_error("staged expert residency mismatch");
    }
  }
  // Reuse the only slot for a different hot expert, then return to the
  // first one. Compare each step against the same uncached workload.
  TestStage::Cache one(layer, 1, 1);
  for (int id : {0, 0, 9, 9, 9, 9, 0, 0, 0, 0, 0}) {
    int repeated[10];
    std::fill_n(repeated, 10, id);
    q.memcpy(routes, repeated, sizeof(repeated));
    stage.run(layer, routes, host_ids, x, mass, out, 1);
    q.memcpy(other, out, sizeof(other)).wait_and_throw();
    stage.run(layer, routes, host_ids, x, mass, out, 1, &one);
    q.memcpy(staged, out, sizeof(staged)).wait_and_throw();
    if (!std::equal(staged, staged + 768, other))
      throw std::runtime_error("stale expert after eviction");
  }
  if (one.slot[0] != 0 || one.slot[9] != -1)
    throw std::runtime_error("cache admission");
  many[0] = -1;
  q.memcpy(ii, many.data(), sizeof(int));
  bool rejected = false;
  try {
    wide.run(layer, ii, back.data(), xx, ww, yy, rows);
  } catch (const std::runtime_error &) {
    rejected = true;
  }
  if (!rejected)
    throw std::runtime_error("bad staged ID accepted");
  ids[0] = -1;
  ids[9] = 512;
  q.memcpy(routes, ids, sizeof(ids));
  gpu.step(q, x, routes, mass, out);
  q.memcpy(got, out, sizeof(got)).wait_and_throw();
  for (float v : got)
    if (std::isfinite(v))
      throw std::runtime_error("invalid route not detected");
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << std::endl;
  return 1;
}
