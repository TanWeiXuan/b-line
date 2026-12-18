// Offline single-sequence correctness and throughput runner. Job rows:
// name, input token count, output cap, mode (0 EOS, 1 fixed, 2 score, 3 check prefill), token IDs.
#include "xenithium/arch/nemochonk/model.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>
#include <stdexcept>
using namespace std;
static double now() {
  return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count();
}
int main(int argc, char **argv) try {
  if (argc != 5)
    throw invalid_argument("usage: xenithium-nemochonk MODEL_DIR CTX JOBS OUT_DIR");
  setbuf(stdout, nullptr);
  int ctx = stoi(argv[2]);
  ifstream jobs(argv[3]);
  filesystem::path out(argv[4]);
  if (!jobs || !filesystem::is_directory(out))
    throw invalid_argument("invalid job file or results directory");
  double start = now();
  printf("phase %.6f load\n", start);
  xenithium::nemochonk::Model native(argv[1], ctx, 0,
                                     std::getenv("XEN_NEMO_GRAPHS") && string(std::getenv("XEN_NEMO_GRAPHS")) == "1");
  xenithium::core::StepModel &model = native;
  printf("loaded %.5f\n", now() - start);
  set<string> seen;
  string name;
  while (jobs >> name) {
    int n, cap, mode;
    if (name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-") != string::npos ||
        !seen.insert(name).second || !(jobs >> n >> cap >> mode) || n < 1 || n > ctx || cap < 1 || cap > ctx - n ||
        mode < 0 || mode > 3)
      throw invalid_argument("invalid request " + name);
    vector<int32_t> ids(n);
    for (auto &id : ids)
      if (!(jobs >> id) || id < 0 || id >= model.vocab())
        throw invalid_argument("bad token");
    auto path = out / (name + (mode == 2 ? ".logits" : ".tokens"));
    if (filesystem::exists(path))
      throw invalid_argument("refusing to overwrite " + path.string());
    ofstream reply(path, ios::binary);
    reply.exceptions(ios::failbit | ios::badbit);
    model.begin(0);
    printf("phase %.6f prefill %s %d\n", now(), name.c_str(), n);
    double t = now();
    if (mode == 2) {
      vector<float> row;
      for (int j = 0; j < n; j++) {
        model.prefill(0, &ids[j], 1, -1);
        model.prefill_logits(row);
        reply.write(reinterpret_cast<const char *>(row.data()), row.size() * sizeof(float));
      }
      reply.close();
      printf("teacher %s %d\n", name.c_str(), n);
      continue;
    }
    if (mode == 3) {
      // Compare exactly the same token IDs. Check the entire vocabulary at
      // each chunk boundary, including the very last partial batch.
      vector<vector<float>> reference;
      for (int j = 0; j < n; ++j) {
        model.prefill(0, &ids[j], 1, -1);
        if ((j + 1) % model.prefill_chunk() == 0 || j + 1 == n) {
          reference.emplace_back();
          model.prefill_logits(reference.back());
        }
      }
      model.begin(0);
      vector<float> row;
      for (int j = 0; j < n; j += model.prefill_chunk()) {
        const int b = min(n - j, model.prefill_chunk());
        model.prefill(0, ids.data() + j, b, j + b < n ? ids[j + b] : -1);
        model.prefill_logits(row);
        if (row != reference[j / model.prefill_chunk()])
          throw runtime_error("prefill mismatch at " + to_string(j + b));
        if (model.prefill_pick() != max_element(row.begin(), row.end()) - row.begin())
          throw runtime_error("greedy pick mismatch");
      }
      reply << model.prefill_pick() << " ";
      reply.close();
      printf("parity %s %d ok\n", name.c_str(), n);
      continue;
    }
    for (int j = 0; j < n; j += model.prefill_chunk()) {
      int b = min(n - j, model.prefill_chunk());
      model.prefill(0, ids.data() + j, b, j + b < n ? ids[j + b] : -1);
      if (n >= 512)
        printf("progress %s %d %.4f\n", name.c_str(), j + b, now() - t);
    }
    int32_t token = model.prefill_pick();
    double first = now();
    printf("phase %.6f decode %s %.4f t/s\n", first, name.c_str(), n / (first - t));
    int count = 0, eos = 0;
    while (true) {
      reply << token << " " << flush;
      ++count;
      if (token == 2 && !eos)
        eos = count;
      if (count == cap || (mode == 0 && eos))
        break;
      model.step({0}, &token);
      model.picks(1, &token);
    }
    double elapsed = now() - first;
    reply.close();
    printf("result %s %d %d %.5f %.5f %.5f %d\n", name.c_str(), n, count, first - t, n / (first - t),
           count == 1 ? 0 : (count - 1) / elapsed, eos);
  }
  if (seen.empty())
    throw runtime_error("no jobs");
  printf("phase %.6f unload\n", now());
  return 0;
} catch (const exception &e) {
  fprintf(stderr, "NemoChonk: %s\n", e.what());
  return 1;
}
