#include "core/queue.h"

#include <chrono>

namespace wf {

EdgeQueue::EdgeQueue(size_t capacity, OverflowPolicy policy, const std::atomic<bool>* stop)
    : capacity_(capacity ? capacity : 1), policy_(policy), stop_(stop) {}

void EdgeQueue::push(Frame frame) {
  if (!frame) return;
  std::unique_lock<std::mutex> lk(mu_);
  if (closed_) return;

  if (queue_.size() >= capacity_) {
    if (policy_ == OverflowPolicy::LATEST) {
      queue_.pop_front();
      dropped_.fetch_add(1);
    } else if (policy_ == OverflowPolicy::DROP_NEW) {
      dropped_.fetch_add(1);
      return;
    } else {
      while (queue_.size() >= capacity_ && !closed_ && !(stop_ && stop_->load())) {
        cv_.wait_for(lk, std::chrono::milliseconds(20));
      }
      if (closed_ || (stop_ && stop_->load())) return;
    }
  }

  queue_.push_back(std::move(frame));
  pushed_.fetch_add(1);
  uint64_t depth = (uint64_t)queue_.size();
  uint64_t prev = peak_.load();
  while (depth > prev && !peak_.compare_exchange_weak(prev, depth)) {
  }
  lk.unlock();
  cv_.notify_all();
}

bool EdgeQueue::pop(Frame& out) {
  std::unique_lock<std::mutex> lk(mu_);
  if (queue_.empty()) return false;
  out = std::move(queue_.front());
  queue_.pop_front();
  lk.unlock();
  cv_.notify_all();
  return true;
}

void EdgeQueue::wait_for_data(int timeout_ms) {
  std::unique_lock<std::mutex> lk(mu_);
  cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms), [this] {
    return !queue_.empty() || closed_ || (stop_ && stop_->load());
  });
}

void EdgeQueue::close() {
  std::lock_guard<std::mutex> lk(mu_);
  closed_ = true;
  cv_.notify_all();
}

bool EdgeQueue::is_closed() const {
  std::lock_guard<std::mutex> lk(mu_);
  return closed_;
}

bool EdgeQueue::drained() const {
  std::lock_guard<std::mutex> lk(mu_);
  return closed_ && queue_.empty();
}

}  // namespace wf
