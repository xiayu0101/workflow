// 跨平台路径/文件工具（纯头文件，框架与插件共用；不依赖 std::filesystem，
// 以便在任意 GCC/MinGW 版本上编译，并正确处理 Windows UTF-8 路径）
#pragma once

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdio>
#include <string>
#include <vector>

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#else
#  include <dirent.h>
#  include <sys/stat.h>
#  include <sys/types.h>
#  include <unistd.h>
#endif

namespace wf {

inline bool is_path_sep(char c) { return c == '/' || c == '\\'; }

#ifdef _WIN32
inline std::wstring utf8_to_wide(const std::string& s) {
  if (s.empty()) return std::wstring();
  int n = ::MultiByteToWideChar(CP_UTF8, 0, s.c_str(), (int)s.size(), nullptr, 0);
  if (n <= 0) return std::wstring();
  std::wstring ws((size_t)n, L'\0');
  ::MultiByteToWideChar(CP_UTF8, 0, s.c_str(), (int)s.size(), &ws[0], n);
  return ws;
}

inline std::string wide_to_utf8(const std::wstring& ws) {
  if (ws.empty()) return std::string();
  int n = ::WideCharToMultiByte(CP_UTF8, 0, ws.c_str(), (int)ws.size(), nullptr, 0, nullptr, nullptr);
  if (n <= 0) return std::string();
  std::string s((size_t)n, '\0');
  ::WideCharToMultiByte(CP_UTF8, 0, ws.c_str(), (int)ws.size(), &s[0], n, nullptr, nullptr);
  return s;
}
#endif

// 以 UTF-8 路径打开文件（Windows 上用 _wfopen 转宽字符，支持含中文/空格的目录）
inline std::FILE* open_file_utf8(const std::string& path, const char* mode) {
#ifdef _WIN32
  return ::_wfopen(utf8_to_wide(path).c_str(), utf8_to_wide(mode).c_str());
#else
  return std::fopen(path.c_str(), mode);
#endif
}

// 拼接路径（统一使用 '/'，Windows API 同样接受正斜杠）
inline std::string join_path(const std::string& a, const std::string& b) {
  if (a.empty()) return b;
  if (b.empty()) return a;
  std::string r = a;
  if (!is_path_sep(r.back())) r.push_back('/');
  size_t i = 0;
  while (i < b.size() && is_path_sep(b[i])) ++i;
  r.append(b, i, std::string::npos);
  return r;
}

// 去掉末尾分隔符
inline std::string strip_trailing_sep(const std::string& p) {
  std::string r = p;
  while (r.size() > 1 && is_path_sep(r.back())) r.pop_back();
  return r;
}

// 目录部分：无分隔符返回空串；"C:/x" -> "C:"；"/a" -> ""（保留根）
inline std::string path_dirname(const std::string& p) {
  size_t pos = p.find_last_of("/\\");
  if (pos == std::string::npos) return std::string();
  if (pos == 0) return std::string();
  return p.substr(0, pos);
}

// 文件名部分（含扩展名）
inline std::string path_basename(const std::string& p) {
  size_t pos = p.find_last_of("/\\");
  if (pos == std::string::npos) return p;
  return p.substr(pos + 1);
}

// 扩展名（小写，含点；无扩展名返回空串）
inline std::string path_ext_lower(const std::string& p) {
  std::string name = path_basename(p);
  size_t pos = name.find_last_of('.');
  if (pos == std::string::npos) return std::string();
  std::string ext = name.substr(pos);
  for (auto& c : ext) c = (char)std::tolower((unsigned char)c);
  return ext;
}

inline bool file_exists(const std::string& path) {
#ifdef _WIN32
  DWORD a = ::GetFileAttributesW(utf8_to_wide(path).c_str());
  return a != INVALID_FILE_ATTRIBUTES && !(a & FILE_ATTRIBUTE_DIRECTORY);
#else
  struct stat st;
  return ::stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
#endif
}

inline bool dir_exists(const std::string& path) {
#ifdef _WIN32
  DWORD a = ::GetFileAttributesW(utf8_to_wide(path).c_str());
  return a != INVALID_FILE_ATTRIBUTES && (a & FILE_ATTRIBUTE_DIRECTORY);
#else
  struct stat st;
  return ::stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
#endif
}

// 递归创建目录（已存在视为成功）
inline bool make_dirs(const std::string& path) {
  if (path.empty()) return false;
  if (dir_exists(path)) return true;
  std::string parent = path_dirname(path);
  if (!parent.empty() && parent != path && !dir_exists(parent)) {
    if (!make_dirs(parent)) return false;
  }
#ifdef _WIN32
  if (::CreateDirectoryW(utf8_to_wide(path).c_str(), nullptr)) return true;
  return ::GetLastError() == ERROR_ALREADY_EXISTS;
#else
  if (::mkdir(path.c_str(), 0755) == 0) return true;
  return errno == EEXIST;
#endif
}

// 列出目录下的普通文件名（不含子目录），按名字排序
inline std::vector<std::string> list_dir_files(const std::string& dir) {
  std::vector<std::string> out;
#ifdef _WIN32
  std::wstring pat = utf8_to_wide(join_path(dir, "*"));
  WIN32_FIND_DATAW fd;
  HANDLE h = ::FindFirstFileW(pat.c_str(), &fd);
  if (h == INVALID_HANDLE_VALUE) return out;
  do {
    if (!(fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) out.push_back(wide_to_utf8(fd.cFileName));
  } while (::FindNextFileW(h, &fd));
  ::FindClose(h);
#else
  DIR* d = ::opendir(dir.c_str());
  if (!d) return out;
  struct dirent* e = nullptr;
  while ((e = ::readdir(d)) != nullptr) {
    std::string name = e->d_name;
    if (name == "." || name == "..") continue;
    if (file_exists(join_path(dir, name))) out.push_back(name);
  }
  ::closedir(d);
#endif
  std::sort(out.begin(), out.end());
  return out;
}

}  // namespace wf
