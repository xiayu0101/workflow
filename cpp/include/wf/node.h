// 节点基类：所有插件节点继承它，实现生命周期与处理函数
#pragma once

#include <string>

#include "wf/host.h"
#include "wf/params.h"
#include "wf/types.h"

namespace wf {

class Node {
 public:
  virtual ~Node() = default;

  // 框架在启动节点线程前调用：绑定节点实例名与已校验参数（插件不要重写）
  void bind(const std::string& name, const Params& params) {
    name_ = name;
    params_ = params;
  }
  const std::string& name() const { return name_; }
  const Params& params() const { return params_; }

  // 生命周期：创建 → bind → on_start → [on_process ...] → on_stop → 销毁
  virtual Status on_start() { return Status::ST_OK; }

  // 处理一轮：
  //   inputs  长度为 nin 的数组，未到达数据的输入端口为空帧（nullptr）；
  //           源节点（nin==0）时 inputs 为 nullptr
  //   outputs 长度为 nout 的数组，初始为空帧；节点把本轮产出写入对应端口
  //   返回值见 Status：OK 表示已写入产出；AGAIN 本轮无产出；EOS 流结束；ERROR 致命错误
  virtual Status on_process(const Frame* const* inputs, Frame* outputs, int nin, int nout) = 0;

  // 收尾：关闭资源、输出统计（此时下游可能尚未结束，不要在此依赖下游状态）
  virtual void on_stop() {}

 protected:
  // 参数读取快捷方法（参数已按插件声明的默认值补全）
  int p_int(const char* key, int def) const { return params_.get_int(key, def); }
  double p_double(const char* key, double def) const { return params_.get_double(key, def); }
  bool p_bool(const char* key, bool def) const { return params_.get_bool(key, def); }
  std::string p_string(const char* key, const char* def) const { return params_.get_string(key, def); }

  // 日志（自动带上节点实例名）
  void log_debug(const std::string& msg) const { host_log(WF_LOG_DEBUG, name_.c_str(), msg); }
  void log_info(const std::string& msg) const { host_log(WF_LOG_INFO, name_.c_str(), msg); }
  void log_warn(const std::string& msg) const { host_log(WF_LOG_WARN, name_.c_str(), msg); }
  void log_error(const std::string& msg) const { host_log(WF_LOG_ERROR, name_.c_str(), msg); }

  // 当前单调时钟（毫秒），与框架、其他插件同一基准
  static double now() { return wf::now_ms(); }

 private:
  std::string name_;
  Params params_;
};

}  // namespace wf
