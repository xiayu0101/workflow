#include "core/framehub.h"

#include <algorithm>
#include <chrono>

namespace wf {

bool FrameSub::pop(std::string& out, int timeout_ms) {
  std::unique_lock<std::mutex> lk(mu_);
  if (q_.empty() && !closed_) {
    cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&] { return !q_.empty() || closed_; });
  }
  if (q_.empty()) return false;
  out = std::move(q_.front());
  q_.pop_front();
  return true;
}

void FrameSub::close() {
  {
    std::lock_guard<std::mutex> lk(mu_);
    closed_ = true;
  }
  cv_.notify_all();
}

void FrameSub::push(const std::string& payload) {
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (closed_) return;
    if (q_.size() >= kMaxQueue) q_.pop_front();   // 慢客户端：丢最旧，保实时
    q_.push_back(payload);
  }
  cv_.notify_one();
}

FrameHub& FrameHub::instance() {
  static FrameHub hub;
  return hub;
}

void FrameHub::publish(const std::string& channel, const std::string& payload) {
  std::vector<std::shared_ptr<FrameSub>> live;
  {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = subs_.find(channel);
    if (it == subs_.end()) return;
    auto& vec = it->second;
    for (auto jt = vec.begin(); jt != vec.end();) {
      if (auto s = jt->lock()) {
        live.push_back(std::move(s));
        ++jt;
      } else {
        jt = vec.erase(jt);
      }
    }
  }
  for (auto& s : live) s->push(payload);
}

std::shared_ptr<FrameSub> FrameHub::subscribe(const std::string& channel) {
  auto sub = std::make_shared<FrameSub>();
  std::lock_guard<std::mutex> lk(mu_);
  subs_[channel].push_back(sub);
  return sub;
}

size_t FrameHub::subscriber_count(const std::string& channel) {
  std::lock_guard<std::mutex> lk(mu_);
  auto it = subs_.find(channel);
  if (it == subs_.end()) return 0;
  size_t n = 0;
  for (auto& w : it->second) {
    if (!w.expired()) ++n;
  }
  return n;
}

}  // namespace wf
