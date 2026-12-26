// 流水线图：配置解析 → 端口校验 → 环检测 → 每节点一线程调度 → 统计
#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "core/json.h"
#include "core/plugin_manager.h"
#include "core/queue.h"
#include "wf/node.h"
#include "wf/types.h"

namespace wf {

struct GraphOptions {
  size_t queue_capacity = 4;                         // 每条连接的队列容量（帧）
  std::string overflow = "latest";                   // 溢出策略: latest|drop|block
  double duration_s = 0.0;                           // 最大运行时长（秒，0=直到所有源结束或手动停止）
};

struct NodeStat {
  std::string id;
  std::string type;
  uint64_t frames_in = 0;     // 收到的帧总数（所有输入端口）
  uint64_t frames_out = 0;    // 发布出去的帧总数（按输出端口计）
  double total_proc_ms = 0.0; // on_process 累计耗时
  double max_proc_ms = 0.0;
  int errors = 0;
  bool finished = false;
};

struct EdgeStat {
  std::string from;
  int from_port = 0;
  std::string to;
  int to_port = 0;
  uint64_t pushed = 0;
  uint64_t dropped = 0;
  uint64_t peak_depth = 0;
  size_t capacity = 0;
  std::string policy;
};

class Graph {
 public:
  Graph();
  ~Graph();

  // 解析配置并构建图（校验节点类型、参数、端口、重复连接、环路）。失败写 err 返回 false
  bool build(const Json& cfg, PluginManager& pm, std::string& err);

  // 阻塞运行，直到所有节点结束 / 达到 duration_s / 被 stop() / 某节点 ERROR
  bool run();

  // 请求停止（线程安全，可从信号/其他线程调用）
  void stop();

  size_t node_count() const { return nodes_.size(); }
  size_t edge_count() const { return edges_.size(); }

  // 运行期实时状态（供 Web 端轮询）：当前已处理帧数 / 错误数（线程安全，可与 run() 并发读）
  struct LiveStat {
    std::string id;
    std::string type;
    uint64_t frames = 0;
    int errors = 0;
  };
  void live_status(std::vector<LiveStat>& out) const;
  bool running() const { return running_.load(); }

  // 结果统计（run() 返回后读取）
  const std::vector<NodeStat>& node_stats() const { return node_stats_; }
  const std::vector<EdgeStat>& edge_stats() const { return edge_stats_; }
  const GraphOptions& options() const { return opts_; }
  double elapsed_ms() const { return elapsed_ms_; }
  bool failed() const { return failed_.load(); }
  const std::string& error_text() const { return error_text_; }

 private:
  struct NodeRuntime {
    std::string id;
    const NodeEntry* entry = nullptr;
    Node* node = nullptr;
    int nin = 0;
    int nout = 0;
    std::vector<EdgeQueue*> in;                 // 每个输入端口对应的队列（未连接为空）
    std::vector<std::vector<EdgeQueue*>> out;   // 每个输出端口扇出到的队列列表
    NodeStat stat;
    std::atomic<uint64_t> live_frames{0};
    std::atomic<int> live_err{0};
    std::thread thread;
  };
  struct EdgeRuntime {
    size_t from_node = 0;
    int from_port = 0;
    size_t to_node = 0;
    int to_port = 0;
    std::unique_ptr<EdgeQueue> queue;
    EdgeStat stat;
  };

  void worker(size_t index);
  void close_outputs(NodeRuntime& rt);

  std::vector<std::unique_ptr<NodeRuntime>> nodes_;
  std::vector<EdgeRuntime> edges_;
  std::vector<NodeStat> node_stats_;
  std::vector<EdgeStat> edge_stats_;
  GraphOptions opts_;
  std::atomic<bool> stop_{false};
  std::atomic<bool> failed_{false};
  std::atomic<int> active_workers_{0};
  std::atomic<bool> running_{false};
  double elapsed_ms_ = 0.0;
  std::string error_text_;
  PluginManager* pm_ = nullptr;
};

}  // namespace wf
