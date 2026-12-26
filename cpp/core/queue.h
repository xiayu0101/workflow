// 节点之间的有界队列：承载帧的流转与溢出策略（背压/丢旧/丢新）
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>

#include "wf/types.h"

namespace wf {

enum class OverflowPolicy { LATEST = 0, DROP_NEW = 1, BLOCK = 2 };

// 一条连接（上游输出端口 → 下游输入端口）一个队列。
// 生产者为上游节点线程，消费者为下游节点线程；容量有限以保证实时性（不无限堆积）。
class EdgeQueue {
 public:
  EdgeQueue(size_t capacity, OverflowPolicy policy, const std::atomic<bool>* stop);

  // 投递一帧。LATEST 满则丢最旧；DROP_NEW 满则丢当前；BLOCK 满则等待空位（可被 close/stop 唤醒）
  void push(Frame frame);

  // 非阻塞取帧，队列空返回 false
  bool pop(Frame& out);

  // 等待「有数据 / 已关闭 / 全局停止」最多 timeout_ms 毫秒（只唤醒，不取帧）
  void wait_for_data(int timeout_ms);

  // 上游结束：不再有数据写入（队列中已有数据仍可被下游取完）
  void close();

  bool is_closed() const;
  // 已关闭且队列为空（下游可以结束）
  bool drained() const;

  uint64_t pushed() const { return pushed_.load(); }
  uint64_t dropped() const { return dropped_.load(); }
  uint64_t peak_depth() const { return peak_.load(); }
  size_t capacity() const { return capacity_; }
  OverflowPolicy policy() const { return policy_; }

 private:
  size_t capacity_;
  OverflowPolicy policy_;
  const std::atomic<bool>* stop_;

  mutable std::mutex mu_;
  std::condition_variable cv_;
  std::deque<Frame> queue_;
  bool closed_ = false;

  std::atomic<uint64_t> pushed_{0};
  std::atomic<uint64_t> dropped_{0};
  std::atomic<uint64_t> peak_{0};
};

}  // namespace wf
