// icpx -O2 -std=c++20 -fsycl probe_links.cpp -o probe_links
// Select just the two intended Level Zero GPUs with ONEAPI_DEVICE_SELECTOR.
#include <sycl/sycl.hpp>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <vector>

int main() try {
  auto devices = sycl::device::get_devices(sycl::info::device_type::gpu);
  if (devices.size() != 2)
    throw std::runtime_error("select exactly two GPUs");
  for (auto &d : devices)
    std::printf("%s\n", d.get_info<sycl::info::device::name>().c_str());
  sycl::context ctx(devices);
  sycl::queue q0(ctx, devices[0], sycl::property::queue::in_order{});
  sycl::queue q1(ctx, devices[1], sycl::property::queue::in_order{});
  constexpr size_t cap = 4 << 20;
  auto *a = sycl::malloc_device<unsigned char>(cap, q0);
  auto *b = sycl::malloc_device<unsigned char>(cap, q1);
  auto *stage = sycl::malloc_host<unsigned char>(cap, q0);
  if (!a || !b || !stage)
    throw std::bad_alloc();
  std::vector<unsigned char> check(cap);
  for (int reverse : {0, 1}) {
    auto &from = reverse ? q1 : q0;
    auto &to = reverse ? q0 : q1;
    auto *src = reverse ? b : a;
    auto *dst = reverse ? a : b;
    for (bool host : {true, false}) {
      for (size_t n : {6144, 12288, 18432, 36864, 49152, 98304, 393216, 1572864, 4194304}) {
        auto copy = [&] {
          if (host) {
            from.memcpy(stage, src, n).wait_and_throw();
            to.memcpy(dst, stage, n).wait_and_throw();
          } else {
            to.memcpy(dst, src, n).wait_and_throw();
          }
        };
        for (size_t i = 0; i < n; ++i)
          check[i] = static_cast<unsigned char>(i * 71 + i / 257 + reverse);
        from.memcpy(src, check.data(), n).wait_and_throw();
        to.memset(dst, 0, n).wait_and_throw();
        for (int i = 0; i < 5; ++i)
          copy();
        std::vector<double> samples;
        using Clock = std::chrono::steady_clock;
        for (int i = 0; i < 101; ++i) {
          auto start = Clock::now();
          copy();
          samples.push_back(std::chrono::duration<double, std::micro>(Clock::now() - start).count());
        }
        to.memcpy(stage, dst, n).wait_and_throw();
        if (!std::equal(check.begin(), check.begin() + n, stage))
          throw std::runtime_error("transfer mismatch");
        std::sort(samples.begin(), samples.end());
        std::printf("%d->%d %s bytes=%zu median_us=%.2f p95_us=%.2f GB_s=%.2f\n", reverse, 1 - reverse,
                    host ? "host" : "device", n, samples[50], samples[95], n / samples[50] / 1000);
      }
    }
  }
  sycl::free(a, ctx);
  sycl::free(b, ctx);
  sycl::free(stage, ctx);
  return 0;
} catch (const std::exception &e) {
  std::fprintf(stderr, "%s\n", e.what());
  return 1;
}
