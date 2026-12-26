// 插件 ABI：命令集、参数描述、参数容器（纯头文件实现，插件无需链接框架库）
#pragma once

#include <cctype>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace wf {

// ABI 版本：框架与插件必须一致，否则拒绝加载（结构体布局随版本变更）
constexpr uint32_t WF_ABI_VERSION = 3u;

enum class ParamType : uint32_t { INT = 0, FLOAT = 1, BOOL = 2, STRING = 3, ENUM = 4 };

// 单个参数的描述（配置界面/命令行 --list 用，框架据此校验取值）
struct ParamDesc {
  const char* name;           // 参数名
  ParamType type;             // 参数类型
  const char* default_value;  // 默认值（字符串形式，非空）
  const char* min_value;      // 下限（仅 INT/FLOAT 有效，可为空）
  const char* max_value;      // 上限（仅 INT/FLOAT 有效，可为空）
  const char* choices;        // 枚举候选，'|' 分隔（仅 ENUM 有效）
  const char* desc;           // 中文说明
};

// 端口描述
struct PortDesc {
  const char* name;    // 端口名（日志/配置里引用）
  const char* format;  // 该端口期望/输出的帧格式，多选用 '|' 分隔，"any" 表示不限
  const char* desc;    // 中文说明
};

// 节点描述：一个插件可导出多个节点，每个节点一份
struct NodeDesc {
  const char* type;       // 全局唯一的节点类型名，如 "source.synthetic"
  const char* category;   // 分类：source / processor / sink
  const char* version;    // 节点版本
  const char* summary;    // 一句话说明
  int num_inputs;         // 输入端口数（0 表示源节点）
  int num_outputs;        // 输出端口数（0 表示汇节点）
  const PortDesc* inputs;   // 输入端口描述数组（num_inputs 个，可为空）
  const PortDesc* outputs;  // 输出端口描述数组（num_outputs 个，可为空）
  int num_params;         // 参数个数
  const ParamDesc* params;  // 参数描述数组（num_params 个，可为空）
};

// 参数容器：键 → 字符串值的扁平表，附带按类型的读取方法（带默认值）
class Params {
 public:
  void set(const std::string& key, const std::string& value) { values_[key] = value; }

  bool has(const char* key) const {
    return key && values_.find(key) != values_.end();
  }

  std::string get_string(const char* key, const char* def) const {
    auto it = values_.find(key ? key : "");
    if (it == values_.end()) return def ? std::string(def) : std::string();
    return it->second;
  }

  int get_int(const char* key, int def) const {
    auto it = values_.find(key ? key : "");
    if (it == values_.end()) return def;
    return std::atoi(it->second.c_str());
  }

  double get_double(const char* key, double def) const {
    auto it = values_.find(key ? key : "");
    if (it == values_.end()) return def;
    return std::atof(it->second.c_str());
  }

  bool get_bool(const char* key, bool def) const {
    auto it = values_.find(key ? key : "");
    if (it == values_.end()) return def;
    std::string v = it->second;
    for (auto& c : v) c = (char)std::tolower((unsigned char)c);
    if (v == "1" || v == "true" || v == "yes" || v == "on") return true;
    if (v == "0" || v == "false" || v == "no" || v == "off") return false;
    return def;
  }

  // 枚举读取：取值不在候选中时回退默认值
  std::string get_enum(const char* key, const char* def, const char* const* choices, int count) const {
    std::string v = get_string(key, def ? def : "");
    for (int i = 0; choices && i < count; ++i) {
      if (v == choices[i]) return v;
    }
    return def ? std::string(def) : std::string();
  }

  const std::map<std::string, std::string>& all() const { return values_; }
  bool empty() const { return values_.empty(); }

 private:
  std::map<std::string, std::string> values_;
};

}  // namespace wf
