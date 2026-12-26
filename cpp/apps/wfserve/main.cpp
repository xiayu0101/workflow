// wfserve：把 workflow_cpp 作为「现有网页前端」的后端
//   - 复用前端静态页面（web/index.html、app.js、style.css，原样不改）
//   - 实现前端用到的 HTTP 接口（node_types / pipelines / logs / models / configs）
//   - 实现 /ws/frames/{channel} WebSocket 推流（JPEG JSON 帧，字段与 Python 版 WebDisplay 一致）
//   - 把前端导出的流水线配置（VideoStreamer → ObjectDetector → ObjectTracker → WebDisplay）
//     直接映射到 C++ 插件（同名节点类型、同名参数）并由 wf_core 调度执行
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dirent.h>
#include <fcntl.h>
#include <limits.h>
#include <unistd.h>
#endif

#include "apps/wfserve/httpd.h"
#include "core/framehub.h"
#include "core/graph.h"
#include "core/json.h"
#include "core/logger.h"
#include "core/paths.h"
#include "core/plugin_manager.h"
#include "wf/path_util.h"
#include "wf/platform.h"

using namespace wf;
using namespace wfsrv;

namespace {

// ---- 全局状态（单进程、单锁）----
std::mutex g_mu;
Json g_doc;                       // workflow.json：{version, active, pipelines:[{id,name,config,clone_of}]}
std::string g_config_path;
std::string g_exe_dir;
std::string g_web_dir;
std::string g_node_types_text = "[]";
PluginManager* g_pm = nullptr;

struct Runtime {
  std::unique_ptr<Graph> graph;
  std::thread runner;
  std::atomic<bool> running{false};
};
std::map<std::string, std::unique_ptr<Runtime>> g_rt;

// ---- 工具 ----
bool read_text_file(const std::string& path, std::string& out) {
  std::FILE* fp = open_file_utf8(path, "rb");
  if (!fp) return false;
  out.clear();
  char buf[8192];
  size_t n;
  while ((n = std::fread(buf, 1, sizeof(buf), fp)) > 0) out.append(buf, n);
  std::fclose(fp);
  return true;
}

bool write_text_file(const std::string& path, const std::string& text) {
  std::FILE* fp = open_file_utf8(path, "wb");
  if (!fp) return false;
  const size_t n = std::fwrite(text.data(), 1, text.size(), fp);
  std::fclose(fp);
  return n == text.size();
}

std::string json_escape(const std::string& s) {
  Json j = jstr(s);
  std::string d = j.dump();
  return d.substr(1, d.size() - 2);
}

Json find_pipeline(const std::string& id) {
  const Json* arr = g_doc.get("pipelines");
  if (!arr || !arr->is_array()) return Json();
  for (const auto& p : arr->arr) {
    if (p.get("id") && p.get("id")->as_string() == id) return p;
  }
  return Json();
}

bool is_display_type(const std::string& type) { return type == "WebDisplay" || type == "WebDisplayH264"; }

// 显示节点通道：<pipelineId>::<channel 参数或节点 id>（与 Python 版 PipelineManager 一致）
std::string channel_of(const std::string& pid, const Json& node) {
  std::string id = node.get("id") ? node.get("id")->as_string() : "";
  const Json* params = node.get("params");
  std::string raw;
  if (params && params->is_object()) {
    if (const Json* ch = params->get("channel")) raw = ch->as_string();
  }
  if (raw.empty()) raw = id;
  return pid + "::" + raw;
}

void save_store() {
  write_text_file(g_config_path, g_doc.dump(2) + "\n");
}

Json channels_json(const std::string& pid, const Json& config) {
  Json arr = jarr();
  const Json* nodes = config.get("nodes");
  if (nodes && nodes->is_array()) {
    for (const auto& n : nodes->arr) {
      const std::string type = n.get("type") ? n.get("type")->as_string() : "";
      if (!is_display_type(type)) continue;
      Json c = jobj();
      c.obj["node"] = jstr(n.get("id") ? n.get("id")->as_string() : "");
      c.obj["channel"] = jstr(channel_of(pid, n));
      // C++ 后端当前统一输出 JPEG（浏览器按 <img> 显示），故通道 codec 始终报 jpeg
      c.obj["codec"] = jstr("jpeg");
      arr.arr.push_back(std::move(c));
    }
  }
  return arr;
}

Json status_json(const std::string& pid, const Json& config) {
  Json st = jobj();
  auto it = g_rt.find(pid);
  bool running = it != g_rt.end() && it->second->running.load();
  st.obj["running"] = jbool(running);
  Json nodes = jarr();
  if (running && it->second->graph) {
    std::vector<Graph::LiveStat> live;
    it->second->graph->live_status(live);
    for (const auto& s : live) {
      Json n = jobj();
      n.obj["name"] = jstr(s.id);
      n.obj["type"] = jstr(s.type);
      n.obj["frames"] = jnum((double)s.frames);
      n.obj["error"] = jstr(s.errors > 0 ? "节点运行出错" : "");
      n.obj["queue"] = jnum(0);
      nodes.arr.push_back(std::move(n));
    }
  }
  st.obj["nodes"] = std::move(nodes);
  Json edges = jarr();
  const Json* es = config.get("edges");
  if (es && es->is_array()) {
    for (const auto& e : es->arr) {
      if (e.is_array()) {
        Json pair = jarr();
        for (const auto& v : e.arr) pair.arr.push_back(jstr(v.as_string()));
        edges.arr.push_back(std::move(pair));
      }
    }
  }
  st.obj["edges"] = std::move(edges);
  return st;
}

Json pipeline_info(const std::string& pid, const Json& pipeline) {
  Json info = jobj();
  const Json cfg_tmp = pipeline;
  const Json* cfg = cfg_tmp.get("config");
  static const Json kEmpty = [] {
    Json j = jobj();
    j.obj["nodes"] = jarr();
    j.obj["edges"] = jarr();
    return j;
  }();
  if (!cfg || !cfg->is_object()) cfg = &kEmpty;

  info.obj["id"] = jstr(pid);
  info.obj["name"] = jstr(pipeline.get("name") ? pipeline.get("name")->as_string() : pid);
  info.obj["config"] = *cfg;
  info.obj["clone_of"] = jstr(pipeline.get("clone_of") ? pipeline.get("clone_of")->as_string() : "");
  auto it = g_rt.find(pid);
  const bool running = it != g_rt.end() && it->second->running.load();
  info.obj["running"] = jbool(running);
  info.obj["status"] = status_json(pid, *cfg);
  info.obj["channels"] = channels_json(pid, *cfg);
  return info;
}

std::string ok_json(const std::string& extra = "") {
  return extra.empty() ? std::string("{\"ok\":true}") : std::string("{\"ok\":true,") + extra + "}";
}

std::string err_json(const std::string& msg) {
  return std::string("{\"ok\":false,\"error\":\"") + json_escape(msg) + "\"}";
}

// 把前端配置（nodes/edges 数组）转换为 wf_core Graph 的配置：
//   - 节点：{id,type,params}（多余字段如 x/y 忽略）
//   - 连接：edges 为 [from,to] 对，转成 {from,to}
//   - 显示节点：params.channel 改写为 <pid>::<raw>（与 Python 版 _prepared_config 一致）
Json build_graph_config(const std::string& pid, const Json& config, std::string& err) {
  Json g = jobj();
  Json nodes = jarr();
  const Json* src_nodes = config.get("nodes");
  if (!src_nodes || !src_nodes->is_array() || src_nodes->arr.empty()) {
    err = "配置里没有节点（nodes 为空）";
    return g;
  }
  for (const auto& n : src_nodes->arr) {
    const std::string id = n.get("id") ? n.get("id")->as_string() : "";
    const std::string type = n.get("type") ? n.get("type")->as_string() : "";
    if (id.empty() || type.empty()) {
      err = "节点缺少 id 或 type";
      return g;
    }
    Json params = jobj();
    if (const Json* p = n.get("params")) {
      if (p->is_object()) params = *p;
    }
    if (is_display_type(type)) {
      std::string raw = params.get("channel") ? params.get("channel")->as_string() : "";
      if (raw.empty()) raw = id;
      params.obj["channel"] = jstr(pid + "::" + raw);
    }
    Json node = jobj();
    node.obj["id"] = jstr(id);
    node.obj["type"] = jstr(type);
    node.obj["params"] = std::move(params);
    nodes.arr.push_back(std::move(node));
  }
  Json edges = jarr();
  const Json* es = config.get("edges");
  if (es && es->is_array()) {
    for (const auto& e : es->arr) {
      std::string from, to;
      if (e.is_array() && e.arr.size() >= 2) {
        from = e.arr[0].as_string();
        to = e.arr[1].as_string();
      } else if (e.is_object()) {
        from = e.get("from") ? e.get("from")->as_string() : "";
        to = e.get("to") ? e.get("to")->as_string() : "";
      }
      if (from.empty() || to.empty()) continue;
      Json ed = jobj();
      ed.obj["from"] = jstr(from);
      ed.obj["to"] = jstr(to);
      edges.arr.push_back(std::move(ed));
    }
  }
  Json run = jobj();
  run.obj["edge_queue"] = jnum(4);
  run.obj["overflow"] = jstr("latest");
  run.obj["duration_s"] = jnum(0);
  g.obj["nodes"] = std::move(nodes);
  g.obj["edges"] = std::move(edges);
  g.obj["run"] = std::move(run);
  return g;
}

std::string start_pipeline(const std::string& pid, const Json* cfg_opt, std::string& err) {
  // 定位流水线
  Json* arr = g_doc.get("pipelines");
  Json* p = nullptr;
  if (arr && arr->is_array()) {
    for (auto& e : arr->arr) {
      if (e.get("id") && e.get("id")->as_string() == pid) { p = &e; break; }
    }
  }
  if (!p) {
    err = "流水线不存在: " + pid;
    return std::string();
  }
  auto& rt = g_rt[pid];
  if (!rt) rt.reset(new Runtime());
  if (rt->running.load()) {
    err = "流水线已在运行";
    return std::string();
  }
  if (cfg_opt && cfg_opt->is_object()) {
    (*p).obj["config"] = *cfg_opt;
    save_store();
  }
  const Json* cfg = p->get("config");
  static const Json kEmpty = [] {
    Json j = jobj();
    j.obj["nodes"] = jarr();
    j.obj["edges"] = jarr();
    return j;
  }();
  if (!cfg || !cfg->is_object()) cfg = &kEmpty;

  std::string gerr;
  Json gcfg = build_graph_config(pid, *cfg, gerr);
  if (!gerr.empty()) {
    err = gerr;
    return std::string();
  }
  auto graph = std::unique_ptr<Graph>(new Graph());
  if (!graph->build(gcfg, *g_pm, gerr)) {
    err = gerr;
    return std::string();
  }
  rt->graph = std::move(graph);
  rt->running.store(true);
  Runtime* raw = rt.get();
  log_write(WF_LOG_INFO, pid.c_str(), "流水线已启动");
  rt->runner = std::thread([raw, pid] {
    bool ok = raw->graph ? raw->graph->run() : false;
    raw->running.store(false);
    log_write(ok ? WF_LOG_INFO : WF_LOG_ERROR, pid.c_str(), ok ? "流水线已结束" : "流水线异常结束");
  });
  return std::string("started");
}

void stop_pipeline(const std::string& pid) {
  auto it = g_rt.find(pid);
  if (it == g_rt.end() || !it->second) return;
  Runtime& rt = *it->second;
  if (rt.graph) rt.graph->stop();
  if (rt.runner.joinable()) rt.runner.join();
  rt.graph.reset();
  rt.running.store(false);
  log_write(WF_LOG_INFO, pid.c_str(), "流水线已停止");
}

// ---- 目录浏览（模型选择器）----
bool path_is_dir(const std::string& p) { return dir_exists(p); }

std::string path_abs_norm(const std::string& p) {
#ifdef _WIN32
  wchar_t buf[4096];
  DWORD n = ::GetFullPathNameW(utf8_to_wide(p).c_str(), 4096, buf, nullptr);
  if (n == 0) return p;
  std::string s = wide_to_utf8(std::wstring(buf, n));
  std::replace(s.begin(), s.end(), '\\', '/');
  return strip_trailing_sep(s);
#else
  char buf[PATH_MAX];
  if (!::realpath(p.c_str(), buf)) {
    // 路径尚不存在时退化为拼接当前目录
    char cwd[PATH_MAX];
    if (::getcwd(cwd, sizeof(cwd)) && !p.empty() && p[0] != '/') return strip_trailing_sep(std::string(cwd) + "/" + p);
    return strip_trailing_sep(p);
  }
  return strip_trailing_sep(std::string(buf));
#endif
}

std::string show_path(const std::string& p, const std::string& root) {
  std::string r = path_abs_norm(root);
  std::string q = path_abs_norm(p);
  std::string low_r = r, low_q = q;
  for (auto& c : low_r) c = (char)std::tolower((unsigned char)c);
  for (auto& c : low_q) c = (char)std::tolower((unsigned char)c);
  if (low_q.size() > low_r.size() && low_q.compare(0, low_r.size(), low_r) == 0 && low_q[low_r.size()] == '/') {
    return q.substr(low_r.size() + 1);
  }
  return q;
}

void list_dir(const std::string& dir, std::vector<std::pair<std::string, bool>>& out) {
  out.clear();
#ifdef _WIN32
  std::string pat = dir + "/*";
  WIN32_FIND_DATAW fd;
  HANDLE h = ::FindFirstFileW(utf8_to_wide(pat).c_str(), &fd);
  if (h == INVALID_HANDLE_VALUE) return;
  do {
    std::string name = wide_to_utf8(fd.cFileName);
    if (name == "." || name == "..") continue;
    out.push_back({name, (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0});
  } while (::FindNextFileW(h, &fd));
  ::FindClose(h);
#else
  DIR* d = ::opendir(dir.c_str());
  if (!d) return;
  struct dirent* e = nullptr;
  while ((e = ::readdir(d)) != nullptr) {
    std::string name = e->d_name;
    if (name == "." || name == "..") continue;
    out.push_back({name, dir_exists(join_path(dir, name))});
  }
  ::closedir(d);
#endif
  std::sort(out.begin(), out.end(), [](const std::pair<std::string, bool>& a, const std::pair<std::string, bool>& b) {
    if (a.second != b.second) return a.second > b.second;
    std::string la = a.first, lb = b.first;
    for (auto& c : la) c = (char)std::tolower((unsigned char)c);
    for (auto& c : lb) c = (char)std::tolower((unsigned char)c);
    return la < lb;
  });
}

std::string handle_models(const HttpReq& req) {
  const std::string root = g_exe_dir;
  std::string d = req.param("dir");
  std::string target = d.empty() ? join_path(root, "models") : (d.size() > 1 && d[1] == ':' ? d : join_path(root, d));
  target = strip_trailing_sep(target);
  if (!path_is_dir(target)) return err_json("目录不存在: " + d);

  Json dirs = jarr(), files = jarr();
  std::vector<std::pair<std::string, bool>> items;
  list_dir(target, items);
  static const char* kExts[] = {".onnx", ".mnn", ".pt", ".engine", ".pth", ".xml"};
  for (const auto& it : items) {
    if (it.first.empty() || it.first[0] == '.') continue;
    const std::string full = join_path(target, it.first);
    if (it.second) {
      Json o = jobj();
      o.obj["name"] = jstr(it.first);
      o.obj["path"] = jstr(show_path(full, root));
      if (dirs.arr.size() < 200) dirs.arr.push_back(std::move(o));
    } else {
      std::string low = it.first;
      for (auto& c : low) c = (char)std::tolower((unsigned char)c);
      std::string ext;
      for (const char* e : kExts) {
        size_t el = std::strlen(e);
        if (low.size() > el && low.compare(low.size() - el, el, e) == 0) { ext = e; break; }
      }
      if (ext.empty()) continue;
      double mb = 0;
#ifdef _WIN32
      WIN32_FILE_ATTRIBUTE_DATA ad;
      if (::GetFileAttributesExW(utf8_to_wide(full).c_str(), GetFileExInfoStandard, &ad)) {
        const long long size = ((long long)ad.nFileSizeHigh << 32) | ad.nFileSizeLow;
        mb = (double)size / 1048576.0;
      }
#else
      struct stat st{};
      if (::stat(full.c_str(), &st) == 0) mb = (double)st.st_size / 1048576.0;
#endif
      Json o = jobj();
      o.obj["name"] = jstr(it.first);
      o.obj["path"] = jstr(show_path(full, root));
      o.obj["size"] = jnum(std::round(mb * 10.0) / 10.0);
      o.obj["ext"] = jstr(ext.substr(1));
      if (files.arr.size() < 300) files.arr.push_back(std::move(o));
    }
  }

  // 快捷入口
  Json shortcuts = jarr();
  {
    std::vector<std::pair<std::string, std::string>> sc;
    sc.push_back({"项目 models/", join_path(root, "models")});
    sc.push_back({"项目根目录", root});
#ifdef _WIN32
    const char* up = std::getenv("USERPROFILE");
#else
    const char* up = std::getenv("HOME");
#endif
    if (up && *up) {
      std::string home = up;
      std::replace(home.begin(), home.end(), '\\', '/');
      sc.push_back({"用户目录", home});
      sc.push_back({"桌面", join_path(home, "Desktop")});
      sc.push_back({"下载", join_path(home, "Downloads")});
    }
    std::vector<std::string> seen;
    for (const auto& s : sc) {
      if (!path_is_dir(s.second)) continue;
      std::string sp = show_path(s.second, root);
      std::string low = sp;
      for (auto& c : low) c = (char)std::tolower((unsigned char)c);
      if (std::find(seen.begin(), seen.end(), low) != seen.end()) continue;
      seen.push_back(low);
      Json o = jobj();
      o.obj["name"] = jstr(s.first);
      o.obj["path"] = jstr(sp);
      shortcuts.arr.push_back(std::move(o));
    }
#ifdef _WIN32
    for (char letter = 'A'; letter <= 'Z'; ++letter) {
      std::string drv = std::string(1, letter) + ":/";
      if (!path_is_dir(drv)) continue;
      Json o = jobj();
      o.obj["name"] = jstr(std::string(1, letter) + ": 盘");
      o.obj["path"] = jstr(drv);
      shortcuts.arr.push_back(std::move(o));
    }
#endif
  }

  // 面包屑
  Json crumbs = jarr();
  {
    std::string cur = path_abs_norm(target);
    std::string prefix;
    size_t i = 0;
    // "C:/a/b" → ["C:/", "C:/a", "C:/a/b"]（Linux "/a/b" → ["/", "/a", "/a/b"]）
#ifdef _WIN32
    if (cur.size() >= 2 && cur[1] == ':') {
      prefix = cur.substr(0, 2) + "/";
      {
        Json o = jobj();
        o.obj["name"] = jstr(cur.substr(0, 2));
        o.obj["path"] = jstr(prefix);
        crumbs.arr.push_back(std::move(o));
      }
      i = 3;
    }
#else
    if (!cur.empty() && cur[0] == '/') {
      prefix = "/";
      Json o = jobj();
      o.obj["name"] = jstr("/");
      o.obj["path"] = jstr(show_path("/", root));
      crumbs.arr.push_back(std::move(o));
      i = 1;
    }
#endif
    while (i < cur.size()) {
      size_t j = cur.find('/', i);
      std::string seg = cur.substr(i, j == std::string::npos ? std::string::npos : j - i);
      if (!seg.empty()) {
        Json o = jobj();
        o.obj["name"] = jstr(seg);
        o.obj["path"] = jstr(show_path(prefix + seg, root));
        crumbs.arr.push_back(std::move(o));
        prefix += seg + "/";
      }
      if (j == std::string::npos) break;
      i = j + 1;
    }
  }

  std::string parent = path_dirname(path_abs_norm(target));
  Json out = jobj();
  out.obj["ok"] = jbool(true);
  out.obj["dir"] = jstr(show_path(target, root));
  out.obj["abs"] = jstr(path_abs_norm(target));
  if (parent != path_abs_norm(target) && !parent.empty()) out.obj["parent"] = jstr(show_path(parent, root));
  else out.obj["parent"] = jnull();
  out.obj["crumbs"] = std::move(crumbs);
  out.obj["dirs"] = std::move(dirs);
  out.obj["files"] = std::move(files);
  out.obj["shortcuts"] = std::move(shortcuts);
  Json exts = jarr();
  for (const char* e : kExts) exts.arr.push_back(jstr(e));
  out.obj["exts"] = std::move(exts);
  return out.dump();
}

// ---- 静态文件 ----
std::string content_type_for(const std::string& path) {
  auto ends = [&](const char* e) {
    size_t n = std::strlen(e);
    return path.size() >= n && path.compare(path.size() - n, n, e) == 0;
  };
  if (ends(".html")) return "text/html; charset=utf-8";
  if (ends(".js")) return "application/javascript; charset=utf-8";
  if (ends(".css")) return "text/css; charset=utf-8";
  if (ends(".json")) return "application/json; charset=utf-8";
  if (ends(".svg")) return "image/svg+xml";
  if (ends(".png")) return "image/png";
  if (ends(".ico")) return "image/x-icon";
  return "application/octet-stream";
}

std::string read_body_or_empty(const std::string& path) {
  std::string t;
  if (!read_text_file(path, t)) return std::string();
  return t;
}

// ---- 路由 ----
void handle_http(const HttpReq& req, HttpRes& res) {
  std::lock_guard<std::mutex> lk(g_mu);
  const std::string& path = req.path;
  const std::string& method = req.method;

  if (path == "/" || path == "/index.html") {
    std::string html = read_body_or_empty(join_path(g_web_dir, "index.html"));
    if (html.empty()) {
      res.send_text("index.html 缺失（web 目录: " + g_web_dir + "）", "text/plain; charset=utf-8", 500);
      return;
    }
    res.send_text(html, "text/html; charset=utf-8");
    return;
  }
  if (path.rfind("/static/", 0) == 0) {
    std::string name = path.substr(8);
    if (name.find("..") != std::string::npos || name.find('/') != std::string::npos || name.find('\\') != std::string::npos) {
      res.send_json(err_json("非法路径"), 400);
      return;
    }
    std::string body = read_body_or_empty(join_path(g_web_dir, name));
    if (body.empty()) {
      res.send_json(err_json("文件不存在: " + name), 404);
      return;
    }
    res.send_text(body, content_type_for(name));
    return;
  }

  if (path == "/api/node_types") {
    res.send_json("{\"types\":" + g_node_types_text + "}");
    return;
  }
  if (path == "/api/sam3/prompt" && method == "POST") {
    Json body;
    std::string perr;
    if (!Json::parse(req.body, body, perr) || !body.is_object()) {
      res.send_json(err_json("无效的 JSON 请求体"), 400);
      return;
    }
    std::string pid = body.get("pipeline_id") ? body.get("pipeline_id")->as_string() : "";
    std::string node_id = body.get("node_id") ? body.get("node_id")->as_string() : "";
    Json p = find_pipeline(pid);
    const Json* cfg = p.get("config");
    const Json* nodes = cfg ? cfg->get("nodes") : nullptr;
    if (!nodes || !nodes->is_array()) {
      res.send_json(err_json("流水线不存在: " + pid), 404);
      return;
    }
    std::string found;
    for (const auto& n : nodes->arr) {
      std::string t = n.get("type") ? n.get("type")->as_string() : "";
      std::string id = n.get("id") ? n.get("id")->as_string() : "";
      if (t == "Sam3Segmenter" && (node_id.empty() || id == node_id)) { found = id; break; }
    }
    if (found.empty()) {
      res.send_json(err_json("流水线中没有匹配的 Sam3Segmenter 节点"), 400);
      return;
    }
    // 全量替换提示状态：前端每次提交 text/points/boxes/mask_points/image_w/image_h/mode
    host_set_node_prompt(found, body.dump());
    Json out = jobj();
    out.obj["ok"] = jbool(true);
    out.obj["node_id"] = jstr(found);
    out.obj["rev"] = jnum(host_node_prompt_rev(found));
    res.send_json(out.dump());
    return;
  }
  if (path == "/api/yoloe/prompt" && method == "POST") {
    Json body;
    std::string perr;
    if (!Json::parse(req.body, body, perr) || !body.is_object()) {
      res.send_json(err_json("无效的 JSON 请求体"), 400);
      return;
    }
    std::string pid = body.get("pipeline_id") ? body.get("pipeline_id")->as_string() : "";
    std::string node_id = body.get("node_id") ? body.get("node_id")->as_string() : "";
    Json p = find_pipeline(pid);
    const Json* cfg = p.get("config");
    const Json* nodes = cfg ? cfg->get("nodes") : nullptr;
    if (!nodes || !nodes->is_array()) {
      res.send_json(err_json("流水线不存在: " + pid), 404);
      return;
    }
    std::string found;
    for (const auto& n : nodes->arr) {
      std::string t = n.get("type") ? n.get("type")->as_string() : "";
      std::string id = n.get("id") ? n.get("id")->as_string() : "";
      if (t == "YoloESegmenter" && (node_id.empty() || id == node_id)) { found = id; break; }
    }
    if (found.empty()) {
      res.send_json(err_json("流水线中没有匹配的 YoloESegmenter 节点"), 400);
      return;
    }
    // 全量替换提示状态：前端提交 labels（数组或逗号分隔字符串）/ text
    int next_rev = host_node_prompt_rev(found) + 1;
    body.obj["prompt_rev"] = jnum(next_rev);
    host_set_node_prompt(found, body.dump());
    Json out = jobj();
    out.obj["ok"] = jbool(true);
    out.obj["node_id"] = jstr(found);
    out.obj["rev"] = jnum(next_rev);
    res.send_json(out.dump());
    return;
  }
  if (path == "/api/logs") {
    Json arr = jarr();
    for (const auto& l : log_tail(400)) arr.arr.push_back(jstr(l));
    Json out = jobj();
    out.obj["logs"] = std::move(arr);
    res.send_json(out.dump());
    return;
  }
  if (path == "/api/models") {
    res.send_json(handle_models(req));
    return;
  }
  if (path == "/api/configs") {
    res.send_json("{\"files\":[{\"name\":\"workflow.json\",\"active\":true}]}");
    return;
  }
  if (path.rfind("/api/configs/", 0) == 0) {
    res.send_json(err_json("C++ 后端仅使用 config/workflow.json，不支持多配置文件操作"));
    return;
  }

  // ---- 流水线接口 ----
  if (path == "/api/pipelines" && method == "GET") {
    Json out = jobj();
    out.obj["active"] = jstr(g_doc.get("active") ? g_doc.get("active")->as_string() : "");
    out.obj["version"] = jnum(2);
    Json arr = jarr();
    if (const Json* ps = g_doc.get("pipelines")) {
      for (const auto& p : ps->arr) {
        arr.arr.push_back(pipeline_info(p.get("id") ? p.get("id")->as_string() : "", p));
      }
    }
    out.obj["pipelines"] = std::move(arr);
    res.send_json(out.dump());
    return;
  }
  if (path == "/api/pipelines" && method == "POST") {
    Json body;
    std::string perr;
    if (!Json::parse(req.body.empty() ? "{}" : req.body, body, perr) || !body.is_object()) body = jobj();
    std::string name = body.get("name") ? body.get("name")->as_string() : "";
    if (name.empty()) name = "工作流 " + std::to_string(g_doc.get("pipelines") ? g_doc.get("pipelines")->arr.size() + 1 : 1);
    static int seq = 0;
    std::string id;
    do {
      char buf[32];
      std::snprintf(buf, sizeof(buf), "p%x%02d", (unsigned)(tick_ms() & 0xFFFFF), ++seq);
      id = buf;
    } while (g_doc.get("pipelines") && find_pipeline(id).is_object());
    Json cfg = jobj();
    cfg.obj["nodes"] = jarr();
    cfg.obj["edges"] = jarr();
    Json p = jobj();
    p.obj["id"] = jstr(id);
    p.obj["name"] = jstr(name);
    p.obj["config"] = std::move(cfg);
    p.obj["clone_of"] = jstr("");
    g_doc.obj["pipelines"].arr.push_back(p);
    g_doc.obj["active"] = jstr(id);
    save_store();
    Json out = jobj();
    out.obj["ok"] = jbool(true);
    out.obj["pipeline"] = pipeline_info(id, find_pipeline(id));
    res.send_json(out.dump());
    return;
  }
  if (path.rfind("/api/pipelines/", 0) == 0) {
    std::string rest = path.substr(std::strlen("/api/pipelines/"));
    std::string pid = rest, action;
    size_t slash = rest.find('/');
    if (slash != std::string::npos) {
      pid = rest.substr(0, slash);
      action = rest.substr(slash + 1);
    }
    Json* arr = g_doc.get("pipelines");
    Json* p = arr && arr->is_array() ? nullptr : nullptr;
    if (arr && arr->is_array()) {
      for (auto& e : arr->arr) {
        if (e.get("id") && e.get("id")->as_string() == pid) { p = &e; break; }
      }
    }
    if (!p) {
      res.send_json(err_json("流水线不存在: " + pid), 404);
      return;
    }

    if (action.empty() && method == "PUT") {
      Json body;
      std::string perr;
      if (!Json::parse(req.body, body, perr) || !body.is_object()) {
        res.send_json(err_json("配置不是合法 JSON: " + perr), 400);
        return;
      }
      (*p).obj["config"] = body;
      save_store();
      Json out = jobj();
      out.obj["ok"] = jbool(true);
      out.obj["pipeline"] = pipeline_info(pid, *p);
      res.send_json(out.dump());
      return;
    }
    if (action.empty() && method == "DELETE") {
      stop_pipeline(pid);
      g_rt.erase(pid);
      Json keep = jarr();
      for (const auto& e : arr->arr) {
        if (e.get("id") && e.get("id")->as_string() == pid) continue;
        keep.arr.push_back(e);
      }
      arr->arr = keep.arr;
      if (g_doc.get("active") && g_doc.get("active")->as_string() == pid) {
        g_doc.obj["active"] = jstr(arr->arr.empty() ? "" : arr->arr[0].get("id")->as_string());
      }
      save_store();
      res.send_json(ok_json());
      return;
    }
    if (action == "start" && method == "POST") {
      Json body;
      const Json* cfg_opt = nullptr;
      if (!req.body.empty()) {
        std::string perr;
        if (Json::parse(req.body, body, perr) && body.is_object() && body.get("config") && body.get("config")->is_object()) {
          cfg_opt = &body.obj["config"];
        }
      }
      // 先按请求体里的配置保存再启动（与 Python 版 start(pid, config) 一致）
      if (cfg_opt) {
        (*p).obj["config"] = *cfg_opt;
        save_store();
        cfg_opt = &(*p).obj["config"];
      }
      std::string serr;
      start_pipeline(pid, nullptr, serr);
      if (!serr.empty()) {
        Json out = jobj();
        out.obj["ok"] = jbool(false);
        out.obj["error"] = jstr(serr);
        res.send_json(out.dump(), 400);
        return;
      }
      Json out = jobj();
      out.obj["ok"] = jbool(true);
      out.obj["pipeline"] = pipeline_info(pid, *p);
      res.send_json(out.dump());
      return;
    }
    if (action == "stop" && method == "POST") {
      stop_pipeline(pid);
      Json out = jobj();
      out.obj["ok"] = jbool(true);
      out.obj["pipeline"] = pipeline_info(pid, *p);
      res.send_json(out.dump());
      return;
    }
    if (action == "activate" && method == "POST") {
      g_doc.obj["active"] = jstr(pid);
      save_store();
      res.send_json(ok_json());
      return;
    }
    if (action == "rename" && method == "POST") {
      Json body;
      std::string perr;
      Json::parse(req.body, body, perr);
      if (body.is_object() && body.get("name")) {
        (*p).obj["name"] = jstr(body.get("name")->as_string());
        save_store();
      }
      Json out = jobj();
      out.obj["ok"] = jbool(true);
      out.obj["pipeline"] = pipeline_info(pid, *p);
      res.send_json(out.dump());
      return;
    }
    if (action == "clone" && method == "POST") {
      static int cseq = 0;
      std::string id;
      do {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "c%x%02d", (unsigned)(tick_ms() & 0xFFFFF), ++cseq);
        id = buf;
      } while (find_pipeline(id).is_object());
      Json np = jobj();
      np.obj["id"] = jstr(id);
      np.obj["name"] = jstr((p->get("name") ? p->get("name")->as_string() : pid) + " 副本");
      np.obj["config"] = p->get("config") ? *p->get("config") : jobj();
      np.obj["clone_of"] = jstr(pid);
      arr->arr.push_back(np);
      g_doc.obj["active"] = jstr(id);
      save_store();
      Json out = jobj();
      out.obj["ok"] = jbool(true);
      out.obj["pipeline"] = pipeline_info(id, find_pipeline(id));
      res.send_json(out.dump());
      return;
    }
    if (action == "status" && method == "GET") {
      res.send_json(pipeline_info(pid, *p).dump());
      return;
    }
  }

  res.send_json(err_json("未知接口: " + method + " " + path), 404);
}

void handle_ws(const HttpReq& req, WsConn& conn) {
  const std::string prefix = "/ws/frames/";
  std::string channel = req.path.rfind(prefix, 0) == 0 ? req.path.substr(prefix.size()) : req.path;
  log_write(WF_LOG_INFO, "ws", ("WebSocket 订阅: " + channel).c_str());
  auto sub = FrameHub::instance().subscribe(channel);
  while (!conn.closed()) {
    std::string msg;
    if (sub->pop(msg, 100)) {
      if (!conn.send_text(msg)) break;
    }
    if (!conn.poll()) break;
  }
  sub->close();
  log_write(WF_LOG_INFO, "ws", ("WebSocket 断开: " + channel).c_str());
}

}  // namespace

int main(int argc, char** argv) {
#ifdef _WIN32
  ::SetConsoleOutputCP(CP_UTF8);
#endif
  int port = 8001;
  std::string host = "127.0.0.1";
  std::string config_path, web_dir, plugins_dir;
  bool autostart = false;
  int log_level = WF_LOG_INFO;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() -> std::string { return i + 1 < argc ? std::string(argv[++i]) : std::string(); };
    if (a == "--port") port = std::atoi(next().c_str());
    else if (a == "--host") host = next();
    else if (a == "--config") config_path = next();
    else if (a == "--web") web_dir = next();
    else if (a == "--plugins") plugins_dir = next();
    else if (a == "--autostart") autostart = true;
    else if (a == "--level") {
      std::string l = next();
      if (l == "debug") log_level = WF_LOG_DEBUG;
      else if (l == "warn") log_level = WF_LOG_WARN;
      else if (l == "error") log_level = WF_LOG_ERROR;
    } else if (a == "--help" || a == "-h") {
      std::printf("用法: wfserve [--port 8001] [--host 127.0.0.1] [--config config/workflow.json]\n"
                  "              [--web web] [--plugins plugins] [--autostart] [--level info]\n");
      return 0;
    }
  }

  install_core_host();
  set_log_level(log_level);
  g_exe_dir = exe_dir();

  g_pm = new PluginManager();
  std::string pdir = plugins_dir;
  if (pdir.empty()) {
    pdir = join_path(g_exe_dir, "plugins");
#ifdef _WIN32
    if (!dir_exists(pdir)) pdir = g_exe_dir;   // 开发构建：插件与 exe 同目录（build/）
#else
    if (!dir_exists(pdir)) pdir = g_exe_dir;   // 开发构建：Linux 下 .so 与可执行文件同目录（build/）
#endif
  }
  int nodes_loaded = g_pm->load_dir(pdir);
  log_write(WF_LOG_INFO, "wfserve", ("插件目录 " + pdir + "，加载节点 " + std::to_string(nodes_loaded) + " 个").c_str());
  if (nodes_loaded == 0) {
    log_write(WF_LOG_ERROR, "wfserve", "未加载到任何插件节点，无法启动流水线");
  }

  if (!web_dir.empty()) {
    g_web_dir = web_dir;
  } else {
    // 依次尝试：dist/web → 源码仓库 frontend（开发构建）→ 旧版 web
    const std::string cands[] = {
        join_path(g_exe_dir, "web"),
        join_path(g_exe_dir, "../../frontend"),
        join_path(g_exe_dir, "../frontend"),
        join_path(g_exe_dir, "../../../frontend"),
        join_path(g_exe_dir, "../web"),
    };
    g_web_dir = join_path(g_exe_dir, "web");
    for (const auto& c : cands) {
      if (dir_exists(join_path(c, "static")) || (file_exists(join_path(c, "index.html")) && file_exists(join_path(c, "app.js")))) {
        g_web_dir = c;
        break;
      }
    }
  }
  if (!config_path.empty()) {
    g_config_path = config_path;
  } else {
    g_config_path = join_path(join_path(g_exe_dir, "config"), "workflow.json");
    if (!file_exists(g_config_path)) {
      const std::string alt = join_path(g_exe_dir, "../../config/workflow.json");   // build/ 下直接运行
      if (file_exists(alt)) g_config_path = alt;
    }
  }
  g_node_types_text = read_body_or_empty(join_path(join_path(g_exe_dir, "config"), "node_types.json"));
  if (g_node_types_text.empty()) g_node_types_text = "[]";

  std::string store_text;
  if (!read_text_file(g_config_path, store_text)) {
    log_write(WF_LOG_ERROR, "wfserve", ("无法读取配置文件: " + g_config_path).c_str());
    return 1;
  }
  std::string jerr;
  if (!Json::parse(store_text, g_doc, jerr) || !g_doc.is_object()) {
    log_write(WF_LOG_ERROR, "wfserve", ("配置文件解析失败: " + jerr).c_str());
    return 1;
  }
  if (!g_doc.get("pipelines") || !g_doc.get("pipelines")->is_array()) {
    Json arr = jarr();
    g_doc.obj["pipelines"] = std::move(arr);
  }

  HttpServer server;
  server.set_handler(handle_http);
  server.set_ws_handler(handle_ws);
  if (!server.start(port, host)) {
    log_write(WF_LOG_ERROR, "wfserve", ("端口监听失败: " + host + ":" + std::to_string(port)).c_str());
    return 1;
  }
  log_write(WF_LOG_INFO, "wfserve", ("已启动: http://" + host + ":" + std::to_string(port) + "/ （C++ 后端）").c_str());
  log_write(WF_LOG_INFO, "wfserve", ("web 目录: " + g_web_dir).c_str());
  log_write(WF_LOG_INFO, "wfserve", ("流水线配置: " + g_config_path).c_str());

  if (autostart) {
    std::lock_guard<std::mutex> lk(g_mu);
    std::string active = g_doc.get("active") ? g_doc.get("active")->as_string() : "";
    if (!active.empty()) {
      std::string err;
      start_pipeline(active, nullptr, err);
      if (!err.empty()) log_write(WF_LOG_ERROR, active.c_str(), ("自动启动失败: " + err).c_str());
    }
  }

  // 常驻：等待进程被终止（Ctrl+C）；退出前停止所有流水线
  for (;;) std::this_thread::sleep_for(std::chrono::milliseconds(500));
  return 0;
}
