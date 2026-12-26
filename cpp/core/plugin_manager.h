// 插件管理器：扫描插件目录、校验 ABI、注册节点、按类型创建节点实例
#pragma once

#include <map>
#include <string>
#include <vector>

#include "wf/params.h"

namespace wf {

struct PluginInfo {
  std::string file;   // 插件文件名（日志显示用）
  uint32_t abi = 0;   // 插件声明的 ABI 版本
  int node_count = 0; // 该插件导出的节点数
  bool ok = false;
  std::string error;
};

// 一个已注册的节点类型：指向插件内的描述表 + 插件导出函数
struct NodeEntry {
  const NodeDesc* desc = nullptr;
  void* create_fn = nullptr;
  void* destroy_fn = nullptr;
  std::string plugin_file;
};

class PluginManager {
 public:
  ~PluginManager();

  // 扫描目录，加载其中所有 .dll（Windows）/ .so（Linux）插件；返回成功加载的节点数
  int load_dir(const std::string& dir);

  // 加载单个插件文件
  bool load_file(const std::string& path, PluginInfo& info);

  // 按节点类型查找
  const NodeEntry* find(const std::string& type) const;

  // 所有已注册节点（按类型名排序）
  std::vector<const NodeEntry*> all_nodes() const;

  // 实例化节点（create_fn 内部会注入宿主服务表），失败返回 nullptr 并写 err
  void* create(const NodeEntry& entry, std::string& err) const;

  // 销毁节点（必须调用插件导出的 destroy，保证分配/释放在同一模块）
  void destroy(const NodeEntry& entry, void* node) const;

  // 参数合并与校验：输入配置 → 补全默认值 + 类型/范围/枚举校验 + 归一化输出
  // 未知参数写入 warns（忽略），非法值返回 false 并写 err
  bool validate_params(const NodeEntry& entry, const Params& input, Params& output,
                       std::string& err, std::string& warns) const;

  const std::vector<PluginInfo>& plugins() const { return plugins_; }

 private:
  struct Handle {
    void* h = nullptr;
    std::string file;
  };
  std::vector<Handle> handles_;
  std::vector<PluginInfo> plugins_;
  std::map<std::string, NodeEntry> nodes_;
};

}  // namespace wf
