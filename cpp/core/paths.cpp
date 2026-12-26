#include "core/paths.h"

#include <vector>

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#else
#  include <unistd.h>
#endif

namespace wf {

std::string exe_path() {
#ifdef _WIN32
  std::vector<wchar_t> buf(4096);
  DWORD n = ::GetModuleFileNameW(nullptr, buf.data(), (DWORD)buf.size());
  if (n == 0) return std::string();
  return wide_to_utf8(std::wstring(buf.data(), n));
#else
  char buf[4096];
  ssize_t n = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
  if (n <= 0) return std::string();
  buf[n] = '\0';
  return std::string(buf);
#endif
}

std::string exe_dir() {
  std::string p = exe_path();
  if (p.empty()) return ".";
  std::string d = path_dirname(p);
  if (d.empty()) return ".";
  return d;
}

}  // namespace wf
