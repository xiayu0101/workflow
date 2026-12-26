#include "core/logger.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <deque>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#include "core/framehub.h"
#include "core/json.h"
#include "core/paths.h"

namespace wf {

namespace {

std::mutex g_log_mu;
std::atomic<int> g_level{WF_LOG_INFO};
std::deque<std::string> g_ring;      // 最近日志环形缓冲（Web 端查看）
const size_t kRingMax = 500;
std::chrono::steady_clock::time_point g_t0 = std::chrono::steady_clock::now();

const char* level_tag(int lv) {
  switch (lv) {
    case WF_LOG_DEBUG: return "DBG";
    case WF_LOG_INFO:  return "INF";
    case WF_LOG_WARN:  return "WRN";
    case WF_LOG_ERROR: return "ERR";
    default:           return "LOG";
  }
}

void host_log_cb(int level, const char* node, const char* msg) {
  log_write(level, node, msg);
}

double host_now_cb() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - g_t0).count();
}

std::string g_exe_dir;
const char* host_exe_dir_cb() { return g_exe_dir.c_str(); }

double host_epoch_cb() {
  return (double)std::chrono::duration_cast<std::chrono::milliseconds>(
             std::chrono::system_clock::now().time_since_epoch()).count();
}

void host_publish_cb(const char* channel, const char* data, uint32_t len, int is_binary) {
  (void)is_binary;   // 总线按字符串承载，二进制分片原样透传
  if (!channel || !data) return;
  FrameHub::instance().publish(channel, std::string(data, len));
}

// 运行期节点提示状态（Web API 写入，交互节点轮询读取）
std::mutex g_prompt_mu;
std::map<std::string, std::string> g_node_prompts;
std::map<std::string, int> g_node_prompt_revs;

void host_set_node_prompt_cb(const char* node_id, const char* json) {
  if (!node_id || !json) return;
  std::lock_guard<std::mutex> lk(g_prompt_mu);
  Json p;
  std::string err;
  int rev = g_node_prompt_revs[node_id] + 1;
  if (Json::parse(json, p, err) && p.is_object()) {
    p.obj["rev"] = jnum(rev);
    g_node_prompts[node_id] = p.dump();
  } else {
    g_node_prompts[node_id] = json;
  }
  g_node_prompt_revs[node_id] = rev;
}

const char* host_get_node_prompt_cb(const char* node_id) {
  static thread_local std::string tls;
  if (!node_id) return "";
  std::lock_guard<std::mutex> lk(g_prompt_mu);
  auto it = g_node_prompts.find(node_id);
  tls = (it == g_node_prompts.end()) ? std::string() : it->second;
  return tls.c_str();
}

HostApi g_host_api{WF_ABI_VERSION, host_log_cb, host_now_cb, host_exe_dir_cb,
                   host_epoch_cb, host_publish_cb,
                   host_set_node_prompt_cb, host_get_node_prompt_cb};

}  // namespace

int host_node_prompt_rev(const std::string& node_id) {
  std::lock_guard<std::mutex> lk(g_prompt_mu);
  auto it = g_node_prompt_revs.find(node_id);
  return (it == g_node_prompt_revs.end()) ? 0 : it->second;
}

void log_write(int level, const char* node, const char* msg) {
  if (level < g_level.load()) return;

  auto now = std::chrono::system_clock::now();
  std::time_t tt = std::chrono::system_clock::to_time_t(now);
  long long ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count() % 1000;
  if (ms < 0) ms += 1000;
  std::tm tm{};
#ifdef _WIN32
  localtime_s(&tm, &tt);
#else
  localtime_r(&tt, &tm);
#endif

  char head[64];
  std::snprintf(head, sizeof(head), "%02d:%02d:%02d.%03d [%s] ", tm.tm_hour, tm.tm_min, tm.tm_sec,
                (int)ms, level_tag(level));

  std::string line(head);
  if (node && *node) {
    line += node;
    line += ": ";
  }
  if (msg) line += msg;
  line += '\n';

  std::lock_guard<std::mutex> lk(g_log_mu);
  std::fputs(line.c_str(), stdout);
  std::fflush(stdout);
  std::string flat = line;
  while (!flat.empty() && (flat.back() == '\n' || flat.back() == '\r')) flat.pop_back();
  g_ring.push_back(std::move(flat));
  while (g_ring.size() > kRingMax) g_ring.pop_front();
}

std::vector<std::string> log_tail(size_t n) {
  std::lock_guard<std::mutex> lk(g_log_mu);
  size_t take = n < g_ring.size() ? n : g_ring.size();
  return std::vector<std::string>(g_ring.end() - (long)take, g_ring.end());
}

void set_log_level(int level) { g_level.store(level); }
int log_level() { return g_level.load(); }

void install_core_host() {
  g_exe_dir = exe_dir();
  bind_host(&g_host_api);
}
const HostApi* core_host_api() { return &g_host_api; }

}  // namespace wf
