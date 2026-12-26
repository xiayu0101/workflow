#include "core/plugin_manager.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>

#include "core/logger.h"
#include "wf/path_util.h"
#include "wf/plugin.h"

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#else
#  include <dlfcn.h>
#endif

namespace wf {

namespace {

void* open_library(const std::string& path) {
#ifdef _WIN32
  return (void*)::LoadLibraryW(utf8_to_wide(path).c_str());
#else
  return ::dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
#endif
}

void close_library(void* h) {
#ifdef _WIN32
  if (h) ::FreeLibrary((HMODULE)h);
#else
  if (h) ::dlclose(h);
#endif
}

void* get_symbol(void* h, const char* name) {
#ifdef _WIN32
  return (void*)::GetProcAddress((HMODULE)h, name);
#else
  return ::dlsym(h, name);
#endif
}

bool parse_int_strict(const std::string& s, long long& out) {
  if (s.empty()) return false;
  errno = 0;
  char* end = nullptr;
  long long v = std::strtoll(s.c_str(), &end, 10);
  if (errno != 0 || !end || *end != '\0' || end == s.c_str()) return false;
  out = v;
  return true;
}

bool parse_double_strict(const std::string& s, double& out) {
  if (s.empty()) return false;
  errno = 0;
  char* end = nullptr;
  double v = std::strtod(s.c_str(), &end);
  if (errno != 0 || !end || *end != '\0' || end == s.c_str()) return false;
  out = v;
  return true;
}

bool in_choices(const char* choices, const std::string& value) {
  if (!choices) return false;
  std::stringstream ss(choices);
  std::string item;
  while (std::getline(ss, item, '|')) {
    if (item == value) return true;
  }
  return false;
}

std::string choices_list(const char* choices) {
  if (!choices) return std::string();
  std::string s(choices);
  for (auto& c : s) c = (c == '|') ? '/' : c;
  return s;
}

}  // namespace

// 注意：析构时不显式 dlclose —— 进程退出阶段卸载 DLL 容易与仍存活的线程/静态对象竞争，
// 交给操作系统回收更安全；需要显式卸载时应先销毁所有节点并调用插件的 shutdown 导出。

PluginManager::~PluginManager() = default;

int PluginManager::load_dir(const std::string& dir) {
  if (!dir_exists(dir)) {
    log_write(WF_LOG_WARN, "plugins", ("插件目录不存在: " + dir).c_str());
    return 0;
  }
  std::vector<std::string> names = list_dir_files(dir);
  int total = 0;
  for (const auto& name : names) {
    std::string ext = path_ext_lower(name);
#ifdef _WIN32
    if (ext != ".dll") continue;
#else
    if (ext != ".so") continue;
#endif
    PluginInfo info;
    if (load_file(join_path(dir, name), info)) total += info.node_count;
  }
  return total;
}

bool PluginManager::load_file(const std::string& path, PluginInfo& info) {
  info = PluginInfo();
  info.file = path_basename(path);

  void* h = open_library(path);
  if (!h) {
    info.error = "加载动态库失败（依赖缺失或与当前系统架构不匹配）";
    plugins_.push_back(info);
    log_write(WF_LOG_WARN, "plugins", (info.file + ": " + info.error).c_str());
    return false;
  }

  auto abi_fn = reinterpret_cast<plugin_abi_fn>(get_symbol(h, "wf_plugin_abi"));
  auto nodes_fn = reinterpret_cast<plugin_nodes_fn>(get_symbol(h, "wf_plugin_nodes"));
  auto create_fn = reinterpret_cast<plugin_create_fn>(get_symbol(h, "wf_plugin_create"));
  auto destroy_fn = reinterpret_cast<plugin_destroy_fn>(get_symbol(h, "wf_plugin_destroy"));

  if (!abi_fn || !nodes_fn || !create_fn || !destroy_fn) {
    info.error = "缺少必须的 ABI 导出函数（wf_plugin_abi/nodes/create/destroy）";
    close_library(h);
    plugins_.push_back(info);
    log_write(WF_LOG_WARN, "plugins", (info.file + ": " + info.error).c_str());
    return false;
  }

  info.abi = abi_fn();
  if (info.abi != WF_ABI_VERSION) {
    std::ostringstream os;
    os << "ABI 版本不匹配: 插件=" << info.abi << " 框架=" << WF_ABI_VERSION;
    info.error = os.str();
    close_library(h);
    plugins_.push_back(info);
    log_write(WF_LOG_WARN, "plugins", (info.file + ": " + info.error).c_str());
    return false;
  }

  int count = 0;
  const NodeDesc* descs = nodes_fn(&count);
  if (!descs || count <= 0) {
    info.error = "插件未导出任何节点";
    close_library(h);
    plugins_.push_back(info);
    log_write(WF_LOG_WARN, "plugins", (info.file + ": " + info.error).c_str());
    return false;
  }

  int registered = 0;
  for (int i = 0; i < count; ++i) {
    const NodeDesc& d = descs[i];
    if (!d.type || !*d.type) {
      log_write(WF_LOG_WARN, "plugins",
                (info.file + ": 第 " + std::to_string(i) + " 个节点缺少 type，跳过").c_str());
      continue;
    }
    if (d.num_inputs < 0 || d.num_inputs > WF_MAX_PORTS || d.num_outputs < 0 || d.num_outputs > WF_MAX_PORTS) {
      log_write(WF_LOG_WARN, "plugins",
                (info.file + ": 节点 " + d.type + " 端口数超出 0..8 限制，跳过").c_str());
      continue;
    }
    if (d.num_params < 0 || (d.num_params > 0 && !d.params)) {
      log_write(WF_LOG_WARN, "plugins", (info.file + ": 节点 " + d.type + " 参数描述缺失，跳过").c_str());
      continue;
    }
    if (nodes_.count(d.type)) {
      log_write(WF_LOG_WARN, "plugins",
                (info.file + ": 节点类型重复注册: " + std::string(d.type) + "，跳过").c_str());
      continue;
    }
    NodeEntry e;
    e.desc = &d;
    e.create_fn = reinterpret_cast<void*>(create_fn);
    e.destroy_fn = reinterpret_cast<void*>(destroy_fn);
    e.plugin_file = info.file;
    nodes_[d.type] = e;
    ++registered;
  }

  if (registered == 0) {
    info.error = "所有节点均未通过校验";
    close_library(h);
    plugins_.push_back(info);
    return false;
  }

  info.ok = true;
  info.node_count = registered;
  handles_.push_back(Handle{h, info.file});
  plugins_.push_back(info);
  log_write(WF_LOG_DEBUG, "plugins",
            (info.file + ": 加载成功，节点数=" + std::to_string(registered)).c_str());
  return true;
}

const NodeEntry* PluginManager::find(const std::string& type) const {
  auto it = nodes_.find(type);
  return it == nodes_.end() ? nullptr : &it->second;
}

std::vector<const NodeEntry*> PluginManager::all_nodes() const {
  std::vector<const NodeEntry*> out;
  out.reserve(nodes_.size());
  for (const auto& kv : nodes_) out.push_back(&kv.second);
  return out;
}

void* PluginManager::create(const NodeEntry& entry, std::string& err) const {
  auto fn = reinterpret_cast<plugin_create_fn>(entry.create_fn);
  Node* node = fn(entry.desc->type, core_host_api());
  if (!node) err = std::string("节点创建失败（工厂函数返回空）: ") + entry.desc->type;
  return node;
}

void PluginManager::destroy(const NodeEntry& entry, void* node) const {
  if (!node) return;
  auto fn = reinterpret_cast<plugin_destroy_fn>(entry.destroy_fn);
  fn(static_cast<Node*>(node));
}

bool PluginManager::validate_params(const NodeEntry& entry, const Params& input, Params& output,
                                    std::string& err, std::string& warns) const {
  const NodeDesc& d = *entry.desc;
  output = Params();
  std::ostringstream w;

  for (int i = 0; i < d.num_params; ++i) {
    const ParamDesc& p = d.params[i];
    const char* def = p.default_value ? p.default_value : "";
    std::string raw = input.has(p.name) ? input.get_string(p.name, def) : std::string(def);

    switch (p.type) {
      case ParamType::INT: {
        long long v = 0;
        if (!parse_int_strict(raw, v)) {
          err = std::string("参数 ") + p.name + " 不是合法整数: '" + raw + "'";
          return false;
        }
        if (p.min_value && *p.min_value) {
          long long lo = 0;
          if (parse_int_strict(p.min_value, lo) && v < lo) {
            err = std::string("参数 ") + p.name + " = " + raw + " 小于下限 " + p.min_value;
            return false;
          }
        }
        if (p.max_value && *p.max_value) {
          long long hi = 0;
          if (parse_int_strict(p.max_value, hi) && v > hi) {
            err = std::string("参数 ") + p.name + " = " + raw + " 超过上限 " + p.max_value;
            return false;
          }
        }
        output.set(p.name, std::to_string(v));
        break;
      }
      case ParamType::FLOAT: {
        double v = 0;
        if (!parse_double_strict(raw, v)) {
          err = std::string("参数 ") + p.name + " 不是合法数值: '" + raw + "'";
          return false;
        }
        if (p.min_value && *p.min_value) {
          double lo = 0;
          if (parse_double_strict(p.min_value, lo) && v < lo) {
            err = std::string("参数 ") + p.name + " = " + raw + " 小于下限 " + p.min_value;
            return false;
          }
        }
        if (p.max_value && *p.max_value) {
          double hi = 0;
          if (parse_double_strict(p.max_value, hi) && v > hi) {
            err = std::string("参数 ") + p.name + " = " + raw + " 超过上限 " + p.max_value;
            return false;
          }
        }
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.10g", v);
        output.set(p.name, buf);
        break;
      }
      case ParamType::BOOL: {
        std::string s = raw;
        for (auto& c : s) c = (char)std::tolower((unsigned char)c);
        if (s == "1" || s == "true" || s == "yes" || s == "on") {
          output.set(p.name, "true");
        } else if (s == "0" || s == "false" || s == "no" || s == "off") {
          output.set(p.name, "false");
        } else {
          err = std::string("参数 ") + p.name + " 不是合法布尔值: '" + raw + "'";
          return false;
        }
        break;
      }
      case ParamType::ENUM: {
        if (!in_choices(p.choices, raw)) {
          err = std::string("参数 ") + p.name + " = '" + raw + "' 不在候选中: " + choices_list(p.choices);
          return false;
        }
        output.set(p.name, raw);
        break;
      }
      case ParamType::STRING:
      default:
        output.set(p.name, raw);
        break;
    }
  }

  // 未声明的参数：提示并忽略
  for (const auto& kv : input.all()) {
    bool known = false;
    for (int i = 0; i < d.num_params; ++i) {
      if (kv.first == d.params[i].name) {
        known = true;
        break;
      }
    }
    if (!known) w << "忽略未声明参数 " << kv.first << "; ";
  }
  warns = w.str();
  return true;
}

}  // namespace wf
