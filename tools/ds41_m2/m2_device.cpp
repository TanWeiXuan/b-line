// Xenithium · ds41 M2 runner, the DEVICE part: the only code in the ds41 tree that opens a card. ONE Level Zero device selected by PCI
// address, layers 0 and 2 + head uploaded through the budgeted SYCL allocator, Forward::run on the golden prompts, taps compared as they
// arrive (m2_judge.hpp), clean exit (queues drained, buffers freed, leak check). No peer access, no second card, no LI_REMOTE.
//
// Safety rules built in (m2prep/WINDOW.md, c222-octo-resets):
//   * refuses to start unless ZE_AFFINITY_MASK and ONEAPI_DEVICE_SELECTOR=level_zero:... are set (so the runtime can only see the pinned card);
//   * refuses when the watchdog pause file is absent (the cron restarts DeepSeek within a minute) unless --no-pause-check;
//   * refuses unless exactly one device is visible and its PCI address is --pci;
//   * S0: the local memory of the card must hold the attention core's SLM tile (53,696 B) before anything is allocated;
//   * every allocation goes through a budget (default 28.3 GiB) so an over-plan fails in our code, not in the driver;
//   * a heartbeat line every 15 s while a long step runs (the window rule is "no output for 120 s: kill").
// NEVER RUN THIS WITHOUT THE OWNER'S OK for the window. Our port on Niluthon's Xenithium (Apache-2.0); DeepSeek-V4.1 code and weights MIT.
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <mutex>
#include <stdexcept>
#include <thread>

#include "device_alloc.hpp"
#include "device_arena.hpp"
#include "device_weights.hpp"
#include "ds41/attn.hpp"
#include "forward.hpp"
#include "m2_common.hpp"
#include "m2_judge.hpp"
#include "runtime_plan.hpp"
#include "xenithium/rt/device.hpp"
#include "xenithium/rt/l0.hpp"

namespace fs = std::filesystem;
namespace ld = xenithium::arch::ds41;
namespace l0 = xenithium::l0;

namespace m2 {

bool device_build() { return true; }
size_t core_slm_bytes() { return xenithium::kernels::ds41::kCoreSlmBytes; }

namespace {
std::atomic<bool> g_stop{false};
// Declared AFTER the buffers it protects, so it is destroyed BEFORE them: on an exception the queues are drained first and no device
// buffer is freed under a running kernel (a free under a kernel can wedge the card / raise a PCIe Unexpected Completion).
struct QueueDrain {
  sycl::queue *a, *b;
  QueueDrain(sycl::queue &x, sycl::queue &y) : a(&x), b(&y) {}
  ~QueueDrain() {
    try { a->wait(); } catch (...) {}
    try { b->wait(); } catch (...) {}
  }
};
void on_signal(int) { g_stop = true; }

using Clock = std::chrono::steady_clock;
double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }
double gib(uint64_t b) { return static_cast<double>(b) / 1073741824.0; }

// prints "<step> still running, N s" every 15 s until destroyed (never reads data another thread writes)
class Heartbeat {
 public:
  explicit Heartbeat(std::string step) : step_(std::move(step)), t0_(Clock::now()), th_([this] {
    std::unique_lock<std::mutex> lk(m_);
    while (!cv_.wait_for(lk, std::chrono::seconds(15), [this] { return done_; })) {
      std::printf("[heartbeat] %s: %.0f s\n", step_.c_str(), since(t0_));
      std::fflush(stdout);
    }
  }) {}
  ~Heartbeat() {
    {
      std::lock_guard<std::mutex> g(m_);
      done_ = true;
    }
    cv_.notify_all();
    th_.join();
    std::printf("[done] %s: %.1f s\n", step_.c_str(), since(t0_));
    std::fflush(stdout);
  }

 private:
  std::string step_;
  Clock::time_point t0_;
  std::mutex m_;
  std::condition_variable cv_;
  bool done_ = false;
  std::thread th_;
};

int refuse(const std::string &why) {
  std::fprintf(stderr, "xenithium-ds41-m2: REFUSED, no device was opened: %s\n", why.c_str());
  return 3;
}
}  // namespace

int run_device(const Options &o) {
  std::signal(SIGINT, on_signal);
  std::signal(SIGTERM, on_signal);

  // ---- guards before anything touches Level Zero ------------------------------------------------------------------------------------
  const char *am = std::getenv("ZE_AFFINITY_MASK"), *ds = std::getenv("ONEAPI_DEVICE_SELECTOR");
  if (!am || !*am) return refuse("ZE_AFFINITY_MASK is not set (pin the one card, see WINDOW.md step 7)");
  if (!ds || std::string(ds).rfind("level_zero:", 0) != 0) return refuse("ONEAPI_DEVICE_SELECTOR must be level_zero:<index of the card>");
  if (!o.no_pause_check && !fs::exists(o.pause_file)) return refuse(o.pause_file + " is absent: the watchdog would restart DeepSeek on this card");
  std::printf("xenithium-ds41-m2 GPU mode: card %s, ZE_AFFINITY_MASK=%s ONEAPI_DEVICE_SELECTOR=%s\n", o.pci.c_str(), am, ds);
  std::fflush(stdout);

  const auto t_start = Clock::now();
  l0::Loader loader = l0::Loader::open();
  if (loader.size() != 1) return refuse(std::to_string(loader.size()) + " devices visible, exactly 1 allowed (check the mask)");
  const l0::DeviceInfo info = loader.info(0);
  std::printf("S0 device: %s, pci %s, vram module %.1f GiB, %u EUs\n", info.name.c_str(), info.pci_bdf().c_str(), gib(info.vram_bytes), info.eu_total());
  if (info.pci_bdf() != o.pci) return refuse("the visible device is " + info.pci_bdf() + ", not " + o.pci);

  xenithium::Device dev = xenithium::Device::open(loader, 0);
  sycl::queue &q = dev.compute();
  const size_t slm = q.get_device().get_info<sycl::info::device::local_mem_size>();
  const uint64_t gmem = q.get_device().get_info<sycl::info::device::global_mem_size>();
  const size_t need = core_slm_bytes();
  std::printf("S0 local_mem_size %zu bytes, attention core needs %zu: %s; global_mem_size %.2f GiB\n", slm, need, slm >= need ? "OK" : "TOO SMALL", gib(gmem));
  if (slm < need) {
    std::fprintf(stderr, "S0 STOP: SLM too small for the core tile. Even the 32-key sub-tile kernel does not fit: stop, report local_mem_size. Nothing was allocated.\n");
    return 4;
  }
  std::fflush(stdout);

  int exit_code = 0;
  uint64_t leaked = 0;
  {
    ld::SyclAllocator dalloc(dev, l0::MemKind::Device);
    const uint64_t cap = std::min<uint64_t>(static_cast<uint64_t>(o.budget_gib * 1073741824.0), dev.budget_vram());
    ld::BudgetAllocator budget(dalloc, cap);
    const ld::Store store = ld::Store::open(store_dirs(o));
    const auto &cfg = store.config();

    // ---- S1 upload --------------------------------------------------------------------------------------------------------------------
    ld::UploadOptions uo;
    uo.verify_sha = o.verify_sha;
    uo.threads = o.threads;
    if (!ld::parse_expert_fmt(o.experts, uo.experts)) return refuse("--experts must be int4 or xf4");
    std::printf("S1 experts: %s\n", o.experts.c_str());
    ld::DeviceWeights dw(store, budget, uo);
    ld::ModelWeights mw;
    QueueDrain drain_all(dev.compute(), dev.sycl_copy());
    for (int L : o.layers) {
      if (g_stop) break;
      {
        Heartbeat hb("upload trunk layer " + std::to_string(L));
        mw.layers.push_back(dw.upload_layer(L));
      }
      {
        Heartbeat hb("upload + repack " + std::to_string(cfg.experts_of(L)) + " experts of layer " + std::to_string(L));
        mw.experts.push_back(dw.upload_experts(L, 0, cfg.experts_of(L)));
      }
    }
    {
      Heartbeat hb("upload embed, head, norm");
      mw.top = dw.upload_top(true, true);
    }
    std::printf("S1 uploaded %.2f GiB (budget live %.2f GiB of %.2f)\n", gib(mw.bytes()), gib(budget.live()), gib(budget.budget()));
    std::fflush(stdout);

    // ---- S2 jobs ----------------------------------------------------------------------------------------------------------------------
    std::filesystem::create_directories(o.out_dir);
    Judge judge(o, cfg.vocab, o.layers.front());
    for (const Job &job : o.jobs) {
      if (g_stop) { std::printf("interrupted: skipping %s\n", job.text().c_str()); break; }
      std::vector<e2e::St> golden;
      int max_n = 1, max_pos = 1;
      for (const std::string &f : job.files()) {
        golden.push_back(e2e::St::open(o.data + "/golden/" + job.variant + "/" + job.prompt + "/" + f + ".safetensors"));
        max_n = std::max<int>(max_n, static_cast<int>(golden.back().numel("embed/ids")));
        max_pos = std::max<int>(max_pos, static_cast<int>(golden.back().numel("final/logits") / cfg.vocab));
      }
      ld::ForwardOptions fo;
      fo.max_rows = max_n;
      fo.max_ctx = o.max_ctx;
      fo.fake_quant = job.variant == "fq1";
      fo.head_rows = max_pos;
      fo.core_split = o.core_split;
      fo.experts = uo.experts;
      fo.fine_taps = o.fine;
      std::printf("\n== job %s: fake_quant %s, max_rows %d, head_rows %d ==\n", job.text().c_str(), fo.fake_quant ? "on" : "off", fo.max_rows, fo.head_rows);
      std::fflush(stdout);
      try {
        ld::Forward fwd(q, budget, cfg, o.layers, fo);
        ld::SeqState st(budget, cfg, o.layers, o.max_ctx);
        QueueDrain drain_job(q, dev.sycl_copy());
        st.reset(q);
        for (size_t fi = 0; fi < golden.size(); ++fi) {
          if (g_stop) break;
          const e2e::St &g = golden[fi];
          const std::vector<int64_t> ids64 = g.i64("embed/ids");
          std::vector<int32_t> ids(ids64.begin(), ids64.end());
          const std::string stem = job.files()[fi];
          judge.begin(job.prompt + "/" + stem + "/" + job.variant, job.prompt + "/" + stem, &g, static_cast<int>(ids.size()));
          fwd.set_tap([&](const std::string &name, const void *host, const char *dtype, int64_t rows, int64_t cols) { judge.on_tap(name, host, dtype, rows, cols); });
          const auto t0 = Clock::now();
          {
            Heartbeat hb(job.text() + " " + stem + " forward, " + std::to_string(ids.size()) + " tokens");
            fwd.run(mw, st, ids.data(), static_cast<int>(ids.size()));
            q.wait();
          }
          judge.end();
          std::printf("%s/%s: %.2f s\n", job.text().c_str(), stem.c_str(), since(t0));
        }
        q.wait();
      } catch (const std::exception &e) {
        std::fprintf(stderr, "job %s failed: %s\n", job.text().c_str(), e.what());
        exit_code = 5;
        break;
      }
    }

    judge.print_summary(stdout);
    if (o.fine) judge.print_ops(stdout);
    judge.write_tsv(o.out_dir + "/m2-report.tsv");
    std::printf("report: %s/m2-report.tsv\n", o.out_dir.c_str());
    if (exit_code == 0) exit_code = judge.all_ok() ? 0 : 1;
    q.wait();
    // weights and the budgeted allocator go out of scope here, in reverse order of creation
    mw = ld::ModelWeights();
    leaked = budget.live();
  }
  dev.compute().wait();
  dev.sycl_copy().wait();
  std::printf("exit: queues drained, buffers freed (live after free: %llu bytes%s), total %.0f s, code %d\n", static_cast<unsigned long long>(leaked), leaked ? " LEAK" : "", since(t_start), exit_code);
  if (leaked && exit_code == 0) exit_code = 5;
  return exit_code;
}

}  // namespace m2
