// 框架侧日志与宿主服务实现
#pragma once

#include <string>
#include <vector>

#include "wf/host.h"

namespace wf {

// 写一条日志（线程安全；格式: HH:MM:SS.mmm [级别] 节点: 消息）
void log_write(int level, const char* node, const char* msg);

void set_log_level(int level);
int log_level();

// 安装框架宿主服务（日志 + 单调时钟），并绑定到框架自身模块
void install_core_host();

// 传给插件的宿主服务表
const HostApi* core_host_api();

// 最近 n 条日志（Web 端 /api/logs 用；每条不含换行，格式同控制台输出）
std::vector<std::string> log_tail(size_t n);

// 运行期节点提示的当前版本号（每次 set_node_prompt 递增，供 /api/sam3/prompt 回传）
int host_node_prompt_rev(const std::string& node_id);

}  // namespace wf
