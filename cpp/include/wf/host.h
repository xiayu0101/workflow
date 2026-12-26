// 宿主服务表：框架通过函数指针向插件提供日志与单调时钟，
// 插件不链接框架库、也不依赖任何全局导出符号，DLL 可以独立加载。
#pragma once

#include <string>

#include "wf/params.h"

namespace wf {

enum LogLevel : int {
  WF_LOG_DEBUG = 0,
  WF_LOG_INFO = 1,
  WF_LOG_WARN = 2,
  WF_LOG_ERROR = 3
};

// 纯 C 布局的函数指针表（跨 DLL 传递安全）
struct HostApi {
  uint32_t abi_version;                            // 必须等于 WF_ABI_VERSION
  void (*log)(int level, const char* node, const char* msg);  // 线程安全写日志
  double (*now_ms)();                              // 单调时钟毫秒（全进程同一基准，用于计算延迟）
  const char* (*exe_dir)();                        // 可执行文件所在目录（UTF-8，无尾斜杠；插件据此找 libs/ 等资源）
  double (*epoch_ms)();                            // 当前墙钟时刻（Unix 毫秒，用于和浏览器 Date.now 对齐）
  // 把一条消息发布到实时帧总线（channel 为推流通道；is_binary=0 表示 UTF-8 文本/JSON，1 表示二进制分片）
  void (*publish)(const char* channel, const char* data, uint32_t len, int is_binary);
  // 运行期提示状态（供 SAM3 等交互节点）：按节点实例名设置/读取 JSON 字符串
  void (*set_node_prompt)(const char* node_id, const char* json);
  const char* (*get_node_prompt)(const char* node_id);
};

// 每个模块（框架或某个插件）各自持有一份 host 指针：由 wf_plugin_create 注入。
// 注意：不能跨模块各自取静态变量，故用 inline 函数内静态变量（每个模块独立实例）。
inline const HostApi*& host_slot() {
  static const HostApi* api = nullptr;
  return api;
}

inline void bind_host(const HostApi* api) { host_slot() = api; }

inline double now_ms() {
  const HostApi* h = host_slot();
  return (h && h->now_ms) ? h->now_ms() : 0.0;
}

inline void host_log(int level, const char* node, const std::string& msg) {
  const HostApi* h = host_slot();
  if (h && h->log) h->log(level, node ? node : "", msg.c_str());
}

// 当前可执行文件目录（UTF-8）
inline std::string host_exe_dir() {
  const HostApi* h = host_slot();
  return (h && h->exe_dir) ? std::string(h->exe_dir()) : std::string();
}

// 当前墙钟时刻（Unix 毫秒）
inline double host_epoch_ms() {
  const HostApi* h = host_slot();
  return (h && h->epoch_ms) ? h->epoch_ms() : 0.0;
}

// 发布一条文本/JSON 消息到实时帧总线
inline void publish_text(const std::string& channel, const std::string& payload) {
  const HostApi* h = host_slot();
  if (h && h->publish) h->publish(channel.c_str(), payload.data(), (uint32_t)payload.size(), 0);
}

// 发布一条二进制数据到实时帧总线
inline void publish_binary(const std::string& channel, const char* data, size_t len) {
  const HostApi* h = host_slot();
  if (h && h->publish) h->publish(channel.c_str(), data, (uint32_t)len, 1);
}

// 设置节点运行期提示（JSON 文本）
inline void host_set_node_prompt(const std::string& node_id, const std::string& json) {
  const HostApi* h = host_slot();
  if (h && h->set_node_prompt) h->set_node_prompt(node_id.c_str(), json.c_str());
}

// 读取节点运行期提示（返回宿主线程内副本，调用方应立即使用）
inline std::string host_get_node_prompt(const std::string& node_id) {
  const HostApi* h = host_slot();
  if (h && h->get_node_prompt) {
    const char* s = h->get_node_prompt(node_id.c_str());
    return s ? std::string(s) : std::string();
  }
  return std::string();
}

}  // namespace wf
