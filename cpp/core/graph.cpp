#include "core/graph.h"

#include <algorithm>
#include <chrono>
#include <sstream>

#include "core/logger.h"

namespace wf {

namespace {

const char* policy_name(OverflowPolicy p) {
  switch (p) {
    case OverflowPolicy::LATEST:  return "latest";
    case OverflowPolicy::DROP_NEW: return "drop";
    default:                      return "block";
  }
}

bool parse_policy(const std::string& s, OverflowPolicy& out) {
  if (s == "latest") { out = OverflowPolicy::LATEST; return true; }
  if (s == "drop") { out = OverflowPolicy::DROP_NEW; return true; }
  if (s == "block") { out = OverflowPolicy::BLOCK; return true; }
  return false;
}

double since_ms(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

}  // namespace

Graph::Graph() = default;

Graph::~Graph() {
  stop();
  for (auto& rt : nodes_) {
    if (rt->thread.joinable()) rt->thread.join();
    if (rt->node && rt->entry && pm_) {
      pm_->destroy(*rt->entry, rt->node);
      rt->node = nullptr;
    }
  }
}

bool Graph::build(const Json& cfg, PluginManager& pm, std::string& err) {
  pm_ = &pm;
  nodes_.clear();
  edges_.clear();

  // ---- 运行选项 ----
  if (const Json* jr = cfg.get("run")) {
    if (jr->is_object()) {
      if (const Json* v = jr->get("edge_queue")) {
        double n = v->as_number((double)opts_.queue_capacity);
        if (n < 1) n = 1;
        if (n > 4096) n = 4096;
        opts_.queue_capacity = (size_t)n;
      }
      if (const Json* v = jr->get("overflow")) {
        std::string p = v->as_string(opts_.overflow);
        OverflowPolicy pol;
        if (parse_policy(p, pol)) {
          opts_.overflow = p;
        } else {
          log_write(WF_LOG_WARN, "graph", ("未知 overflow 策略: " + p + "，使用默认 latest").c_str());
          opts_.overflow = "latest";
        }
      }
      if (const Json* v = jr->get("duration_s")) {
        opts_.duration_s = std::max(0.0, v->as_number(0.0));
      }
    }
  }
  OverflowPolicy policy = OverflowPolicy::LATEST;
  parse_policy(opts_.overflow, policy);

  // ---- 节点 ----
  const Json* jnodes = cfg.get("nodes");
  if (!jnodes || !jnodes->is_array() || jnodes->arr.empty()) {
    err = "配置缺少非空的 nodes 数组";
    return false;
  }
  std::map<std::string, size_t> index;
  for (size_t i = 0; i < jnodes->arr.size(); ++i) {
    const Json& jn = jnodes->arr[i];
    if (!jn.is_object()) {
      err = "nodes[" + std::to_string(i) + "] 必须是对象";
      return false;
    }
    const Json* jid = jn.get("id");
    const Json* jtype = jn.get("type");
    std::string id = jid ? jid->as_string() : std::string();
    std::string type = jtype ? jtype->as_string() : std::string();
    if (id.empty() || type.empty()) {
      err = "nodes[" + std::to_string(i) + "] 缺少 id 或 type";
      return false;
    }
    if (index.count(id)) {
      err = "节点 id 重复: " + id;
      return false;
    }
    const NodeEntry* entry = pm.find(type);
    if (!entry) {
      err = "节点 " + id + " 使用了未注册的类型 '" + type + "'（检查 plugins 目录与 --list 输出）";
      return false;
    }

    // 读取参数（JSON 标量 → 字符串），再由框架按描述补全默认值、校验类型与范围
    Params input;
    if (const Json* jp = jn.get("params")) {
      if (!jp->is_object()) {
        err = "节点 " + id + " 的 params 必须是对象";
        return false;
      }
      for (const auto& kv : jp->obj) {
        if (kv.second.is_object() || kv.second.is_array()) {
          err = "节点 " + id + " 参数 " + kv.first + " 只能是标量值";
          return false;
        }
        input.set(kv.first, kv.second.scalar_string());
      }
    }
    Params merged;
    std::string perr, pwarn;
    if (!pm.validate_params(*entry, input, merged, perr, pwarn)) {
      err = "节点 " + id + " 参数校验失败: " + perr;
      return false;
    }
    if (!pwarn.empty()) log_write(WF_LOG_WARN, id.c_str(), pwarn.c_str());

    std::string cerr_text;
    void* raw = pm.create(*entry, cerr_text);
    if (!raw) {
      err = "节点 " + id + " 创建失败: " + cerr_text;
      return false;
    }
    Node* node = static_cast<Node*>(raw);
    node->bind(id, merged);

    auto rt = std::unique_ptr<NodeRuntime>(new NodeRuntime());
    rt->id = id;
    rt->entry = entry;
    rt->node = node;
    rt->nin = entry->desc->num_inputs;
    rt->nout = entry->desc->num_outputs;
    rt->in.assign((size_t)rt->nin, nullptr);
    rt->out.resize((size_t)rt->nout);
    rt->stat.id = id;
    rt->stat.type = type;
    index[id] = nodes_.size();
    nodes_.push_back(std::move(rt));
  }

  // ---- 连接 ----
  const Json* jedges = cfg.get("edges");
  if (jedges && !jedges->is_array()) {
    err = "edges 必须是数组";
    return false;
  }
  if (jedges) {
    for (size_t i = 0; i < jedges->arr.size(); ++i) {
      const Json& je = jedges->arr[i];
      if (!je.is_object()) {
        err = "edges[" + std::to_string(i) + "] 必须是对象";
        return false;
      }
      std::string from = je.get("from") ? je.get("from")->as_string() : std::string();
      std::string to = je.get("to") ? je.get("to")->as_string() : std::string();
      int from_port = je.get("from_port") ? (int)je.get("from_port")->as_number(0) : 0;
      int to_port = je.get("to_port") ? (int)je.get("to_port")->as_number(0) : 0;
      if (!index.count(from) || !index.count(to)) {
        err = "edges[" + std::to_string(i) + "] 引用了不存在的节点: " + from + " -> " + to;
        return false;
      }
      size_t fi = index[from], ti = index[to];
      if (from_port < 0 || from_port >= nodes_[fi]->nout) {
        err = "节点 " + from + " 没有输出端口 " + std::to_string(from_port);
        return false;
      }
      if (to_port < 0 || to_port >= nodes_[ti]->nin) {
        err = "节点 " + to + " 没有输入端口 " + std::to_string(to_port);
        return false;
      }
      if (nodes_[ti]->in[(size_t)to_port] != nullptr) {
        err = "节点 " + to + " 的输入端口 " + std::to_string(to_port) + " 已被占用（每个输入端口只允许一条入边）";
        return false;
      }

      EdgeRuntime er;
      er.from_node = fi;
      er.from_port = from_port;
      er.to_node = ti;
      er.to_port = to_port;
      er.queue.reset(new EdgeQueue(opts_.queue_capacity, policy, &stop_));
      er.stat.from = from;
      er.stat.from_port = from_port;
      er.stat.to = to;
      er.stat.to_port = to_port;
      er.stat.capacity = opts_.queue_capacity;
      er.stat.policy = policy_name(policy);

      EdgeQueue* q = er.queue.get();
      nodes_[ti]->in[(size_t)to_port] = q;
      nodes_[fi]->out[(size_t)from_port].push_back(q);
      edges_.push_back(std::move(er));
    }
  }

  // ---- 环路检测（Kahn 拓扑排序）----
  {
    std::vector<int> indeg(nodes_.size(), 0);
    std::vector<std::vector<size_t>> adj(nodes_.size());
    for (const auto& e : edges_) {
      adj[e.from_node].push_back(e.to_node);
      indeg[e.to_node]++;
    }
    std::vector<size_t> q;
    for (size_t i = 0; i < nodes_.size(); ++i) {
      if (indeg[i] == 0) q.push_back(i);
    }
    size_t visited = 0;
    while (!q.empty()) {
      size_t u = q.back();
      q.pop_back();
      ++visited;
      for (size_t v : adj[u]) {
        if (--indeg[v] == 0) q.push_back(v);
      }
    }
    if (visited != nodes_.size()) {
      err = "流水线存在环路（有向环），无法按数据流执行";
      return false;
    }
  }

  // ---- 结构性提示 ----
  for (const auto& rt : nodes_) {
    for (int p = 0; p < rt->nin; ++p) {
      if (rt->in[(size_t)p] == nullptr) {
        std::string msg = "输入端口 " + std::to_string(p) + " 未连接，节点不会收到数据";
        log_write(WF_LOG_WARN, rt->id.c_str(), msg.c_str());
      }
    }
    for (int p = 0; p < rt->nout; ++p) {
      if (rt->out[(size_t)p].empty()) {
        std::string msg = "输出端口 " + std::to_string(p) + " 未连接，产出将被丢弃";
        log_write(WF_LOG_WARN, rt->id.c_str(), msg.c_str());
      }
    }
  }
  return true;
}

void Graph::close_outputs(NodeRuntime& rt) {
  for (auto& vec : rt.out) {
    for (EdgeQueue* q : vec) q->close();
  }
}

void Graph::worker(size_t idx) {
  NodeRuntime& rt = *nodes_[idx];
  bool start_ok = true;

  Status st = rt.node->on_start();
  if (st == Status::ST_ERROR) {
    start_ok = false;
    rt.stat.errors++;
    failed_.store(true);
    log_write(WF_LOG_ERROR, rt.id.c_str(), "on_start 失败，停止流水线");
  }

  if (start_ok && st != Status::ST_EOS) {
    const int nin = rt.nin;
    const int nout = rt.nout;
    while (!stop_.load() && !failed_.load()) {
      Frame in[WF_MAX_PORTS];
      const Frame* in_ptrs[WF_MAX_PORTS];
      Frame out[WF_MAX_PORTS];
      int got = 0;

      if (nin > 0) {
        for (int p = 0; p < nin; ++p) {
          EdgeQueue* q = rt.in[(size_t)p];
          if (!q) continue;
          Frame f;
          if (q->pop(f) && f) {
            in[p] = std::move(f);
            ++got;
          }
        }
        if (got == 0) {
          // 找到一个尚未排空/未关闭的输入口等它；全部已关闭且为空 → 本节点收尾
          EdgeQueue* wait_on = nullptr;
          for (int p = 0; p < nin; ++p) {
            EdgeQueue* q = rt.in[(size_t)p];
            if (q && !q->drained()) {
              wait_on = q;
              break;
            }
          }
          if (!wait_on) break;
          wait_on->wait_for_data(20);
          continue;
        }
      }

      for (int p = 0; p < nin; ++p) in_ptrs[p] = &in[p];

      auto t0 = std::chrono::steady_clock::now();
      Status s = rt.node->on_process(nin > 0 ? in_ptrs : nullptr, out, nin, nout);
      double dt = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

      if (got) {
        rt.stat.frames_in += (uint64_t)got;
        rt.live_frames.store(rt.stat.frames_in);
      }

      if (s == Status::ST_OK) {
        rt.stat.total_proc_ms += dt;
        if (dt > rt.stat.max_proc_ms) rt.stat.max_proc_ms = dt;
        for (int p = 0; p < nout; ++p) {
          if (!out[p]) continue;
          for (EdgeQueue* q : rt.out[(size_t)p]) q->push(out[p]);
          rt.stat.frames_out++;
        }
        if (nout > 0) rt.live_frames.store(rt.stat.frames_out);
      } else if (s == Status::ST_AGAIN) {
        // 源节点空转：避免忙等烧 CPU
        if (nin == 0) std::this_thread::sleep_for(std::chrono::milliseconds(1));
      } else if (s == Status::ST_EOS) {
        break;
      } else {
        rt.stat.errors++;
        rt.live_err.store(rt.stat.errors);
        failed_.store(true);
        log_write(WF_LOG_ERROR, rt.id.c_str(), "on_process 返回 ERROR，停止流水线");
        break;
      }
    }
    rt.node->on_stop();
  } else if (start_ok) {
    rt.node->on_stop();
  }

  close_outputs(rt);
  rt.stat.finished = true;
  active_workers_.fetch_sub(1);
}

void Graph::stop() { stop_.store(true); }

void Graph::live_status(std::vector<LiveStat>& out) const {
  out.clear();
  out.reserve(nodes_.size());
  for (const auto& rt : nodes_) {
    LiveStat s;
    s.id = rt->id;
    s.type = rt->stat.type;
    s.frames = rt->live_frames.load();
    s.errors = rt->live_err.load();
    out.push_back(std::move(s));
  }
}

bool Graph::run() {
  if (nodes_.empty()) {
    error_text_ = "流水线为空";
    return false;
  }
  stop_.store(false);
  failed_.store(false);
  running_.store(true);
  active_workers_.store((int)nodes_.size());

  auto t0 = std::chrono::steady_clock::now();
  for (size_t i = 0; i < nodes_.size(); ++i) {
    nodes_[i]->thread = std::thread(&Graph::worker, this, i);
  }

  while (active_workers_.load() > 0) {
    if (failed_.load()) break;
    if (opts_.duration_s > 0 && since_ms(t0) >= opts_.duration_s * 1000.0) break;
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }

  stop_.store(true);
  for (auto& e : edges_) e.queue->close();
  for (auto& rt : nodes_) {
    if (rt->thread.joinable()) rt->thread.join();
  }
  elapsed_ms_ = since_ms(t0);
  running_.store(false);
  if (failed_.load() && error_text_.empty()) error_text_ = "节点运行出错，详见上方 ERR 日志";

  node_stats_.clear();
  for (const auto& rt : nodes_) node_stats_.push_back(rt->stat);
  edge_stats_.clear();
  for (const auto& e : edges_) {
    EdgeStat s = e.stat;
    s.pushed = e.queue->pushed();
    s.dropped = e.queue->dropped();
    s.peak_depth = e.queue->peak_depth();
    edge_stats_.push_back(s);
  }
  return !failed_.load();
}

}  // namespace wf
