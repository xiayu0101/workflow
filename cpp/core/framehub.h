// 实时帧总线：显示插件发布 → WebSocket 连接按通道订阅
// 与 Python 版 FrameHub 等价（这里只需要「文本/二进制 payload 广播」与按通道订阅）
#pragma once

#include <condition_variable>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace wf {

// 单个订阅者（一个 WebSocket 连接）的收件队列：只保留最新若干条，慢客户端丢旧数据不阻塞推流端
class FrameSub {
 public:
  // 取一条消息；超时/已关闭且队列为空返回 false
  bool pop(std::string& out, int timeout_ms);
  void close();
  void push(const std::string& payload);

 private:
  static const size_t kMaxQueue = 4;   // 约 160ms@25fps，落后即丢旧帧保实时
  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<std::string> q_;
  bool closed_ = false;
};

class FrameHub {
 public:
  static FrameHub& instance();

  // 发布一条消息到通道（没有订阅者时直接返回）
  void publish(const std::string& channel, const std::string& payload);

  // 订阅通道（返回的句柄析构时自动从通道摘除）
  std::shared_ptr<FrameSub> subscribe(const std::string& channel);

  size_t subscriber_count(const std::string& channel);

 private:
  FrameHub() = default;
  std::mutex mu_;
  std::map<std::string, std::vector<std::weak_ptr<FrameSub>>> subs_;
};

}  // namespace wf
