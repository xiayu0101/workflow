// 定位可执行文件所在目录：用于在任何工作目录/任何机器上找到随包的 plugins 与 config
#pragma once

#include <string>

#include "wf/path_util.h"

namespace wf {

// 可执行文件完整路径（UTF-8）
std::string exe_path();
// 可执行文件所在目录（不带结尾分隔符；取不到时返回 "."）
std::string exe_dir();

}  // namespace wf
