// Xenithium · muse arch: a small row-range thread pool for the host forward.
// Changed in 2026 by nxtlvltech: new arch module for an unofficial B-Line port (not upstream; see NOTICE, CHANGES.md).
#pragma once

#include <atomic>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace xenithium::arch::muse {

// run(n, f) calls f(i) for i in [0, n): on the calling thread and the workers, work-stealing by atomic
// index. A job object lives until the next job is published, so a worker that wakes late still sees it.
class Pool {
 public:
  explicit Pool(int threads) {
    for (int i = 1; i < threads; ++i) workers_.emplace_back([this] { worker(); });
  }
  ~Pool() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
    }
    cv_.notify_all();
    for (auto &t : workers_) t.join();
  }
  int threads() const { return static_cast<int>(workers_.size()) + 1; }

  template <class F>
  void run(int n, F &&f) {
    if (n <= 0) return;
    if (workers_.empty() || n < 2 * (static_cast<int>(workers_.size()) + 1)) {  // small ranges: the wake cost dominates
      for (int i = 0; i < n; ++i) f(i);
      return;
    }
    auto job = std::make_shared<JobHolder>();
    job->f = [&f](int i) { f(i); };
    job->n = n;
    {
      std::lock_guard<std::mutex> lk(mu_);
      job_ = job;
    }
    cv_.notify_all();
    for (;;) {
      const int i = job->next.fetch_add(1);
      if (i >= n) break;
      f(i);
    }
    std::unique_lock<std::mutex> lk(mu_);
    done_.wait(lk, [&] { return job->claimed == static_cast<int>(workers_.size()) && job->active.load() == 0; });
  }

 private:
  struct JobHolder {
    std::function<void(int)> f;
    int n = 0;
    std::atomic<int> next{0};
    std::atomic<int> active{0};
    int claimed = 0;
  };
  void worker() {
    std::shared_ptr<JobHolder> last;
    for (;;) {
      std::shared_ptr<JobHolder> j;
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return stop_ || (job_ != nullptr && job_ != last); });
        if (stop_) return;
        j = job_;
        last = j;
        ++j->claimed;
        j->active.fetch_add(1);
      }
      for (;;) {
        const int i = j->next.fetch_add(1);
        if (i >= j->n) break;
        j->f(i);
      }
      if (j->active.fetch_sub(1) == 1) {
        std::lock_guard<std::mutex> lk(mu_);
        done_.notify_all();
      }
    }
  }

  std::vector<std::thread> workers_;
  std::mutex mu_;
  std::condition_variable cv_, done_;
  std::shared_ptr<JobHolder> job_;
  bool stop_ = false;
};

}  // namespace xenithium::arch::muse
