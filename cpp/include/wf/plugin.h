// 插件 ABI 导出约定与单节点插件样板宏
#pragma once

#include <cstring>

#include "wf/node.h"

#ifdef WF_BUILD_PLUGIN
#  ifdef _WIN32
#    define WF_EXPORT __declspec(dllexport)
#  else
#    define WF_EXPORT __attribute__((visibility("default")))
#  endif
#else
#  define WF_EXPORT
#endif

namespace wf {
using plugin_abi_fn = uint32_t (*)();
using plugin_nodes_fn = const NodeDesc* (*)(int* count);
using plugin_create_fn = Node* (*)(const char* type, const HostApi* host);
using plugin_destroy_fn = void (*)(Node* node);
using plugin_shutdown_fn = void (*)();
}  // namespace wf

// 单节点插件样板：在插件 .cpp 末尾写 WF_DEFINE_SINGLE_NODE_PLUGIN(MyNode) 即可导出全部 ABI 函数。
//   wf_plugin_abi()      -> ABI 版本
//   wf_plugin_nodes(n)   -> 该插件导出的节点描述数组
//   wf_plugin_create()   -> 按类型名创建节点实例（同时注入宿主服务表）
//   wf_plugin_destroy()  -> 销毁实例（在插件模块内 delete，保证释放方与分配方一致）
//   wf_plugin_shutdown() -> 卸载前回调（本插件无全局资源，留空）
#define WF_DEFINE_SINGLE_NODE_PLUGIN(NODE_CLASS)                                                  \
  extern "C" WF_EXPORT uint32_t wf_plugin_abi() { return wf::WF_ABI_VERSION; }                    \
  extern "C" WF_EXPORT const wf::NodeDesc* wf_plugin_nodes(int* count) {                          \
    if (count) *count = 1;                                                                        \
    return &NODE_CLASS::desc();                                                                   \
  }                                                                                               \
  extern "C" WF_EXPORT wf::Node* wf_plugin_create(const char* type, const wf::HostApi* host) {    \
    if (!host || host->abi_version != wf::WF_ABI_VERSION) return nullptr;                          \
    wf::bind_host(host);                                                                          \
    if (!type || std::strcmp(type, NODE_CLASS::desc().type) != 0) return nullptr;                 \
    return new NODE_CLASS();                                                                      \
  }                                                                                               \
  extern "C" WF_EXPORT void wf_plugin_destroy(wf::Node* node) { delete node; }                    \
  extern "C" WF_EXPORT void wf_plugin_shutdown() {}
