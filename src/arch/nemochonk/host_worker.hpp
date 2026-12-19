#pragma once

#include <condition_variable>
#include <future>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>

namespace xenithium::nemochonk {

// A pipeline stage has at most one outstanding CPU expert call. Keep the
// submitting thread and its OpenMP team alive across blocks and chunks.
class HostWorker {
public:
  struct Ticket {
    std::future<void> done;
    explicit Ticket(std::future<void> f) : done(std::move(f)) {}
    Ticket(Ticket &&) = default;
    ~Ticket() {
      // A failed GPU submission may unwind before the normal join. Finish
      // reading the block's buffers before they can be reused or destroyed.
      if (done.valid())
        done.wait();
    }
    void join() { done.get(); }
  };

  HostWorker() : worker([this] { run(); }) {}
  ~HostWorker() {
    {
      std::lock_guard lock(mutex);
      stop = true;
    }
    wake.notify_one();
    worker.join();
  }
  template <class Fn> Ticket submit(Fn &&fn) {
    std::packaged_task<void()> task(std::forward<Fn>(fn));
    auto result = task.get_future();
    {
      std::lock_guard lock(mutex);
      if (pending.valid())
        throw std::logic_error("CPU expert job already pending");
      pending = std::move(task);
    }
    wake.notify_one();
    return Ticket(std::move(result));
  }

private:
  std::mutex mutex;
  std::condition_variable wake;
  bool stop = false;
  std::packaged_task<void()> pending;
  std::thread worker;
  void run() {
    for (;;) {
      std::packaged_task<void()> task;
      {
        std::unique_lock lock(mutex);
        wake.wait(lock, [this] { return stop || pending.valid(); });
        if (!pending.valid())
          return;
        task = std::move(pending);
      }
      task();
    }
  }
};
} // namespace xenithium::nemochonk
