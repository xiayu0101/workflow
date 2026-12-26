// 极简 HTTP/1.1 + WebSocket 服务器（Windows Winsock2 / Linux POSIX socket，无第三方依赖）
// 只覆盖 wfserve 需要的部分：GET/POST/PUT/DELETE、请求体、WS 文本/二进制推送、ping/pong。
#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace wfsrv {

struct HttpReq {
  std::string method;
  std::string path;    // 已 URL 解码，不含 query
  std::string query;   // 原始 query 串
  std::string body;
  std::map<std::string, std::string> headers;   // 键为小写

  std::string param(const std::string& key) const;   // query 参数（已 URL 解码）
  std::string header(const std::string& key) const;
  bool wants_websocket() const;
};

struct HttpRes {
  int status = 200;
  std::string content_type = "application/json; charset=utf-8";
  std::string body;
  std::vector<std::pair<std::string, std::string>> headers;

  void send_json(const std::string& s, int code = 200) { status = code; content_type = "application/json; charset=utf-8"; body = s; }
  void send_text(const std::string& s, const std::string& ct = "text/plain; charset=utf-8", int code = 200) {
    status = code; content_type = ct; body = s;
  }
};

// WebSocket 连接（升级后由处理器使用；处理器返回即关闭）
class WsConn {
 public:
  bool send_text(const std::string& payload);
  bool send_binary(const char* data, size_t len);
  // 非阻塞地处理客户端控制帧（ping → pong、close → 返回 false）
  bool poll();
  bool closed() const { return closed_; }

 private:
  friend class HttpServer;
  intptr_t sock_ = -1;
  bool closed_ = false;
};

using HttpHandler = std::function<void(const HttpReq&, HttpRes&)>;
using WsHandler = std::function<void(const HttpReq&, WsConn&)>;

class HttpServer {
 public:
  ~HttpServer();
  bool start(int port, const std::string& host = "127.0.0.1");
  void set_handler(HttpHandler h) { handler_ = std::move(h); }
  void set_ws_handler(WsHandler h) { ws_handler_ = std::move(h); }

 private:
  void accept_loop();
  void serve(intptr_t sock);
  bool upgrade(const HttpReq& req, intptr_t sock);
  intptr_t listen_ = -1;
  int port_ = 0;
  HttpHandler handler_;
  WsHandler ws_handler_;
  std::atomic<bool> stop_{false};
  std::thread thread_;
};

// 工具函数（main 里也用）
std::string url_decode(const std::string& s);
std::string b64_encode(const uint8_t* data, size_t len);

}  // namespace wfsrv
