// wfrun：命令行运行器。加载插件 → 解析流水线配置 → 建图 → 运行 → 输出统计
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "core/graph.h"
#include "core/json.h"
#include "core/logger.h"
#include "core/paths.h"
#include "core/plugin_manager.h"
#include "wf/path_util.h"
#include "wf/plugin.h"

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#else
#  include <signal.h>
#endif

namespace {

std::atomic<bool> g_signal_stop{false};

#ifdef _WIN32
BOOL WINAPI ctrl_handler(DWORD type) {
  if (type == CTRL_C_EVENT || type == CTRL_BREAK_EVENT || type == CTRL_CLOSE_EVENT) {
    g_signal_stop.store(true);
    return TRUE;
  }
  return FALSE;
}
#else
void sig_handler(int) { g_signal_stop.store(true); }
#endif

void out(const std::string& s) {
  std::fputs(s.c_str(), stdout);
  std::fputc('\n', stdout);
  std::fflush(stdout);
}

// 显示宽度：中日韩字符按 2 列算（UTF-8 多字节），用于终端表格对齐
size_t disp_width(const std::string& s) {
  size_t w = 0;
  for (size_t i = 0; i < s.size();) {
    unsigned char c = (unsigned char)s[i];
    if (c < 0x80) { w += 1; i += 1; }
    else if ((c & 0xE0) == 0xC0) { w += 1; i += 2; }
    else if ((c & 0xF0) == 0xE0) { w += 2; i += 3; }
    else if ((c & 0xF8) == 0xF0) { w += 2; i += 4; }
    else { w += 1; i += 1; }
  }
  return w;
}

std::string pad(const std::string& s, size_t width) {
  size_t w = disp_width(s);
  std::string r = s;
  if (w < width) r.append(width - w, ' ');
  return r;
}

std::string fmt_double(double v, int prec) {
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.*f", prec, v);
  return buf;
}

std::string range_text(const wf::ParamDesc& p) {
  if (p.type == wf::ParamType::INT || p.type == wf::ParamType::FLOAT) {
    std::string r;
    if (p.min_value && *p.min_value) r += std::string("≥") + p.min_value;
    if (p.max_value && *p.max_value) r += std::string(r.empty() ? "" : " ") + "≤" + p.max_value;
    return r;
  }
  if (p.type == wf::ParamType::ENUM && p.choices) return std::string("候选: ") + p.choices;
  return "";
}

std::string type_text(wf::ParamType t) {
  switch (t) {
    case wf::ParamType::INT:    return "int";
    case wf::ParamType::FLOAT:  return "float";
    case wf::ParamType::BOOL:   return "bool";
    case wf::ParamType::STRING: return "string";
    case wf::ParamType::ENUM:   return "enum";
  }
  return "?";
}

void print_usage() {
  out("用法: wfrun [全局选项] <命令> [参数]");
  out("");
  out("命令:");
  out("  list                         列出已加载的插件、节点与参数");
  out("  run <pipeline.json>          运行流水线（Ctrl+C 可提前停止）");
  out("  validate <pipeline.json>     只校验配置，不运行");
  out("  version                      显示版本");
  out("  help                         显示本帮助");
  out("");
  out("全局选项:");
  out("  --plugins <dir>   指定插件目录（默认 <exe目录>/plugins）");
  out("  --level <lvl>     日志级别: debug|info|warn|error（默认 info）");
}

void print_node_detail(const wf::NodeEntry* e, bool verbose) {
  const wf::NodeDesc& d = *e->desc;
  std::ostringstream os;
  os << "  " << pad(d.type, 22) << " [" << pad(d.category ? d.category : "-", 9) << "] v"
     << (d.version ? d.version : "-") << "  (" << e->plugin_file << ")";
  out(os.str());
  out(std::string("      说明: ") + (d.summary ? d.summary : ""));

  if (d.num_inputs == 0) {
    out("      输入: 无（源节点）");
  } else {
    for (int i = 0; i < d.num_inputs; ++i) {
      const wf::PortDesc& p = d.inputs[i];
      std::ostringstream s;
      s << "      输入[" << i << "] " << p.name << " : " << p.format << "  " << (p.desc ? p.desc : "");
      out(s.str());
    }
  }
  if (d.num_outputs == 0) {
    out("      输出: 无（汇节点）");
  } else {
    for (int i = 0; i < d.num_outputs; ++i) {
      const wf::PortDesc& p = d.outputs[i];
      std::ostringstream s;
      s << "      输出[" << i << "] " << p.name << " : " << p.format << "  " << (p.desc ? p.desc : "");
      out(s.str());
    }
  }
  if (d.num_params == 0) {
    out("      参数: 无");
  } else if (verbose) {
    out("      参数:");
    for (int i = 0; i < d.num_params; ++i) {
      const wf::ParamDesc& p = d.params[i];
      std::ostringstream s;
      s << "        " << pad(p.name, 14) << " " << pad(type_text(p.type), 7) << " 默认=" << p.default_value;
      std::string r = range_text(p);
      if (!r.empty()) s << "  " << r;
      s << "  " << (p.desc ? p.desc : "");
      out(s.str());
    }
  } else {
    std::ostringstream s;
    s << "      参数: ";
    for (int i = 0; i < d.num_params; ++i) {
      if (i) s << ", ";
      s << d.params[i].name << "=" << d.params[i].default_value;
    }
    out(s.str());
  }
}

void cmd_list(wf::PluginManager& pm) {
  const auto& plugins = pm.plugins();
  std::ostringstream head;
  head << "已加载插件 " << plugins.size() << " 个：";
  out(head.str());
  for (const auto& p : plugins) {
    std::ostringstream s;
    s << "  " << (p.ok ? "[OK ] " : "[ERR] ") << p.file;
    if (p.ok) {
      s << "  ABI=" << p.abi << "  节点数=" << p.node_count;
    } else {
      s << "  " << p.error;
    }
    out(s.str());
  }
  auto nodes = pm.all_nodes();
  out("");
  out("可用节点 " + std::to_string(nodes.size()) + " 个：");
  for (const auto* e : nodes) print_node_detail(e, true);
}

std::string resolve_config(const std::string& arg) {
  if (wf::file_exists(arg)) return arg;
  std::string ex = wf::exe_dir();
  if (wf::file_exists(wf::join_path(ex, arg))) return wf::join_path(ex, arg);
  std::string base = wf::path_basename(arg);
  if (wf::file_exists(wf::join_path(wf::join_path(ex, "config"), base)))
    return wf::join_path(wf::join_path(ex, "config"), base);
  return std::string();
}

void print_plan(const wf::Json& cfg, const wf::Graph& g) {
  const std::string name = cfg.get("name") && cfg.get("name")->is_string() ? cfg.get("name")->str : "";
  const wf::GraphOptions& o = g.options();
  std::ostringstream os;
  os << "流水线" << (name.empty() ? "" : " '" + name + "'") << "："
     << g.node_count() << " 节点 / " << g.edge_count() << " 连接"
     << "，队列容量=" << o.queue_capacity << "，溢出策略=" << o.overflow
     << "，时长限制=" << (o.duration_s > 0 ? (std::to_string((int)(o.duration_s * 1000)) + " ms") : std::string("不限"));
  out(os.str());
  (void)cfg;
}

void print_report(const wf::Graph& g, const std::string& config_path) {
  std::ostringstream os;
  os << "\n========== 运行报告 ==========\n";
  os << "配置: " << config_path << "\n";
  os << "总耗时: " << fmt_double(g.elapsed_ms(), 1) << " ms   结果: " << (g.failed() ? "失败" : "成功") << "\n";
  if (g.failed() && !g.error_text().empty()) os << "错误: " << g.error_text() << "\n";
  os << "\n节点统计:\n";
  os << "  " << pad("节点", 16) << pad("类型", 22) << pad("入帧", 8) << pad("出帧", 8)
     << pad("平均耗时ms", 14) << pad("最大耗时ms", 14) << "错误\n";
  for (const auto& s : g.node_stats()) {
    double avg = s.frames_out > 0 ? s.total_proc_ms / (double)s.frames_out : 0.0;
    os << "  " << pad(s.id, 16) << pad(s.type, 22) << pad(std::to_string(s.frames_in), 8)
       << pad(std::to_string(s.frames_out), 8) << pad(fmt_double(avg, 2), 14)
       << pad(fmt_double(s.max_proc_ms, 2), 14) << s.errors << "\n";
  }
  if (!g.edge_stats().empty()) {
    os << "\n连接统计（队列峰值/容量，丢弃=因溢出丢弃的帧数）:\n";
    for (const auto& e : g.edge_stats()) {
      os << "  " << pad(e.from + ":" + std::to_string(e.from_port), 20) << "-> "
         << pad(e.to + ":" + std::to_string(e.to_port), 20) << pad("推送=" + std::to_string(e.pushed), 14)
         << pad("丢弃=" + std::to_string(e.dropped), 12) << "峰值=" << e.peak_depth << "/" << e.capacity
         << " 策略=" << e.policy << "\n";
    }
  }
  out(os.str());
}

}  // namespace

int main(int argc, char** argv) {
#ifdef _WIN32
  ::SetConsoleOutputCP(CP_UTF8);  // 让中文日志在 Windows 控制台正常显示
#endif
  wf::install_core_host();

  std::string plugins_dir;
  std::string level = "info";
  std::string cmd;
  std::vector<std::string> rest;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--plugins" && i + 1 < argc) {
      plugins_dir = argv[++i];
    } else if (a == "--level" && i + 1 < argc) {
      level = argv[++i];
    } else if (a == "--help" || a == "-h") {
      cmd = "help";
    } else if (cmd.empty()) {
      cmd = a;
    } else {
      rest.push_back(a);
    }
  }

  if (level == "debug") wf::set_log_level(wf::WF_LOG_DEBUG);
  else if (level == "warn") wf::set_log_level(wf::WF_LOG_WARN);
  else if (level == "error") wf::set_log_level(wf::WF_LOG_ERROR);
  else wf::set_log_level(wf::WF_LOG_INFO);

  if (cmd.empty() || cmd == "help") {
    print_usage();
    return cmd.empty() ? 1 : 0;
  }
  if (cmd == "version") {
    out("wfrun 1.0.0 (workflow_cpp, ABI " + std::to_string(wf::WF_ABI_VERSION) + ")");
    return 0;
  }

  const std::string pdir = plugins_dir.empty() ? wf::join_path(wf::exe_dir(), "plugins") : plugins_dir;
  wf::PluginManager pm;
  auto t0 = std::chrono::steady_clock::now();
  int node_count = pm.load_dir(pdir);
  double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

  std::ostringstream banner;
  banner << "wfrun 1.0.0 (ABI " << wf::WF_ABI_VERSION << ") 插件目录: " << pdir;
  out(banner.str());
  {
    std::ostringstream s;
    s << std::fixed << std::setprecision(1) << "已加载 " << node_count << " 个节点，用时 " << load_ms
      << " ms";
    out(s.str());
  }

  if (cmd == "list") {
    cmd_list(pm);
    return 0;
  }

  if (cmd != "run" && cmd != "validate") {
    out("未知命令: " + cmd);
    print_usage();
    return 1;
  }
  if (rest.empty()) {
    out("缺少流水线配置文件路径");
    return 1;
  }

  std::string cfg_path = resolve_config(rest[0]);
  if (cfg_path.empty()) {
    out("找不到配置文件: " + rest[0] + "（已尝试当前目录、可执行文件目录及 <exe目录>/config）");
    return 1;
  }

  wf::Json cfg;
  std::string err;
  if (!wf::Json::parse_file(cfg_path, cfg, err)) {
    out("配置解析失败: " + err);
    return 1;
  }
  if (!cfg.is_object()) {
    out("配置根节点必须是 JSON 对象");
    return 1;
  }

  wf::Graph graph;
  if (!graph.build(cfg, pm, err)) {
    out("构建流水线失败: " + err);
    return 1;
  }
  print_plan(cfg, graph);

  if (cmd == "validate") {
    out("配置校验通过。");
    return 0;
  }

#ifdef _WIN32
  ::SetConsoleCtrlHandler(ctrl_handler, TRUE);
#else
  ::signal(SIGINT, sig_handler);
  ::signal(SIGTERM, sig_handler);
#endif

  std::atomic<bool> finished{false};
  std::thread watcher([&] {
    while (!finished.load()) {
      if (g_signal_stop.load()) {
        out("\n收到中断信号，正在停止流水线…");
        graph.stop();
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(30));
    }
  });

  bool ok = graph.run();
  finished.store(true);
  watcher.join();

  print_report(graph, cfg_path);
  if (!ok) {
    out("运行失败: " + graph.error_text());
    return 2;
  }
  return 0;
}
