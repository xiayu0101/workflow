// 跨平台系统抽象（框架/插件共用，纯头文件）：
//   - 动态库加载（Windows LoadLibraryW / POSIX dlopen）
//   - 毫秒计时（GetTickCount64 / clock_gettime）
//   - ONNX Runtime 动态库文件名与 CreateSession 路径类型（Windows wchar_t*，Linux char*）
#pragma once

#include <chrono>
#include <cstdint>
#include <string>

#include "wf/path_util.h"

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#else
#  include <dlfcn.h>
#endif

namespace wf {

inline void* load_library_utf8(const std::string& path) {
#ifdef _WIN32
  return (void*)::LoadLibraryW(utf8_to_wide(path).c_str());
#else
  return ::dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
#endif
}

inline void* lib_symbol(void* h, const char* name) {
  if (!h) return nullptr;
#ifdef _WIN32
  return (void*)::GetProcAddress((HMODULE)h, name);
#else
  return ::dlsym(h, name);
#endif
}

inline void unload_library(void* h) {
  if (!h) return;
#ifdef _WIN32
  ::FreeLibrary((HMODULE)h);
#else
  ::dlclose(h);
#endif
}

inline uint64_t tick_ms() {
  return (uint64_t)std::chrono::duration_cast<std::chrono::milliseconds>(
             std::chrono::steady_clock::now().time_since_epoch()).count();
}

inline const char* ort_lib_name() {
#ifdef _WIN32
  return "onnxruntime.dll";
#else
  return "libonnxruntime.so";
#endif
}

#ifdef _WIN32
inline std::wstring ort_path(const std::string& p) { return utf8_to_wide(p); }
#else
inline std::string ort_path(const std::string& p) { return p; }
#endif

}  // namespace wf
