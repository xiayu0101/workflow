#include "apps/wfserve/httpd.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <unistd.h>
#include <cerrno>
#include <csignal>
#endif

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>

#ifdef _MSC_VER
#pragma comment(lib, "ws2_32.lib")
#endif

namespace wfsrv {

namespace {

#ifdef _WIN32
using sock_t = SOCKET;
const sock_t kInvalidSock = INVALID_SOCKET;
#else
using sock_t = int;
const sock_t kInvalidSock = -1;
#endif

// ---- 套接字薄封装（Windows SOCKET ↔ POSIX int）----
void close_sock(intptr_t s) {
#ifdef _WIN32
  ::closesocket((SOCKET)s);
#else
  ::close((int)s);
#endif
}

int sock_send(intptr_t s, const char* data, int len) {
#ifdef _WIN32
  return ::send((SOCKET)s, data, len, 0);
#else
  ssize_t r = ::send((int)s, data, (size_t)len, MSG_NOSIGNAL);   // 对端关闭时不触发 SIGPIPE
  if (r < 0 && errno == EINTR) return 0;
  return (int)r;
#endif
}

int sock_recv(intptr_t s, char* buf, int len) {
#ifdef _WIN32
  return ::recv((SOCKET)s, buf, len, 0);
#else
  ssize_t r = ::recv((int)s, buf, (size_t)len, 0);
  if (r < 0 && errno == EINTR) return -2;
  return (int)r;
#endif
}

void sock_shutdown_wr(intptr_t s) {
#ifdef _WIN32
  ::shutdown((SOCKET)s, SD_SEND);
#else
  ::shutdown((int)s, SHUT_WR);
#endif
}

void set_nodelay(intptr_t s) {
  int yes = 1;
  ::setsockopt((sock_t)s, IPPROTO_TCP, TCP_NODELAY, (const char*)&yes, sizeof(yes));
}

std::string to_lower(std::string s) {
  for (auto& c : s) c = (char)std::tolower((unsigned char)c);
  return s;
}

std::string trim(const std::string& s) {
  size_t a = s.find_first_not_of(" \t\r\n");
  if (a == std::string::npos) return std::string();
  size_t b = s.find_last_not_of(" \t\r\n");
  return s.substr(a, b - a + 1);
}

// ---- SHA1（WebSocket 握手用）----
struct Sha1 {
  uint32_t h[5] = {0x67452301, 0xEFCDAB89, 0x98BADCFE, 0x10325476, 0xC3D2E1F0};
  uint8_t buf[64];
  size_t buflen = 0;
  uint64_t total = 0;

  static uint32_t rol(uint32_t v, int n) { return (v << n) | (v >> (32 - n)); }

  void block(const uint8_t* p) {
    uint32_t w[80];
    for (int i = 0; i < 16; ++i) {
      w[i] = ((uint32_t)p[i * 4] << 24) | ((uint32_t)p[i * 4 + 1] << 16) | ((uint32_t)p[i * 4 + 2] << 8) | p[i * 4 + 3];
    }
    for (int i = 16; i < 80; ++i) w[i] = rol(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1);
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4];
    for (int i = 0; i < 80; ++i) {
      uint32_t f, k;
      if (i < 20) { f = (b & c) | ((~b) & d); k = 0x5A827999; }
      else if (i < 40) { f = b ^ c ^ d; k = 0x6ED9EBA1; }
      else if (i < 60) { f = (b & c) | (b & d) | (c & d); k = 0x8F1BBCDC; }
      else { f = b ^ c ^ d; k = 0xCA62C1D6; }
      uint32_t t = rol(a, 5) + f + e + k + w[i];
      e = d; d = c; c = rol(b, 30); b = a; a = t;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e;
  }

  void update(const uint8_t* data, size_t len) {
    total += len;
    while (len > 0) {
      size_t take = std::min(len, sizeof(buf) - buflen);
      std::memcpy(buf + buflen, data, take);
      buflen += take;
      data += take;
      len -= take;
      if (buflen == 64) { block(buf); buflen = 0; }
    }
  }

  void finish(uint8_t out[20]) {
    const uint64_t bits = total * 8;
    uint8_t pad = 0x80;
    update(&pad, 1);
    uint8_t zero = 0;
    while (buflen != 56) update(&zero, 1);
    uint8_t lenbe[8];
    for (int i = 0; i < 8; ++i) lenbe[i] = (uint8_t)(bits >> (56 - 8 * i));
    update(lenbe, 8);
    for (int i = 0; i < 5; ++i) {
      out[i * 4] = (uint8_t)(h[i] >> 24);
      out[i * 4 + 1] = (uint8_t)(h[i] >> 16);
      out[i * 4 + 2] = (uint8_t)(h[i] >> 8);
      out[i * 4 + 3] = (uint8_t)h[i];
    }
  }
};

const char* status_text(int code) {
  switch (code) {
    case 200: return "OK";
    case 400: return "Bad Request";
    case 404: return "Not Found";
    case 405: return "Method Not Allowed";
    case 409: return "Conflict";
    case 500: return "Internal Server Error";
    default: return "OK";
  }
}

bool send_all(intptr_t s, const char* data, size_t len) {
  size_t sent = 0;
  while (sent < len) {
    int n = sock_send(s, data + sent, (int)std::min<size_t>(len - sent, 1 << 20));
    if (n <= 0) return false;
    sent += (size_t)n;
  }
  return true;
}

void sleep_ms(int ms) {
#ifdef _WIN32
  ::Sleep((DWORD)ms);
#else
  ::usleep((useconds_t)ms * 1000);
#endif
}

}  // namespace

std::string b64_encode(const uint8_t* data, size_t len) {
  static const char* T = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve(((len + 2) / 3) * 4);
  size_t i = 0;
  for (; i + 2 < len; i += 3) {
    const uint32_t v = ((uint32_t)data[i] << 16) | ((uint32_t)data[i + 1] << 8) | data[i + 2];
    out.push_back(T[(v >> 18) & 63]);
    out.push_back(T[(v >> 12) & 63]);
    out.push_back(T[(v >> 6) & 63]);
    out.push_back(T[v & 63]);
  }
  if (i + 1 == len) {
    const uint32_t v = (uint32_t)data[i] << 16;
    out.push_back(T[(v >> 18) & 63]);
    out.push_back(T[(v >> 12) & 63]);
    out += "==";
  } else if (i + 2 == len) {
    const uint32_t v = ((uint32_t)data[i] << 16) | ((uint32_t)data[i + 1] << 8);
    out.push_back(T[(v >> 18) & 63]);
    out.push_back(T[(v >> 12) & 63]);
    out.push_back(T[(v >> 6) & 63]);
    out += '=';
  }
  return out;
}

std::string url_decode(const std::string& s) {
  std::string o;
  o.reserve(s.size());
  for (size_t i = 0; i < s.size(); ++i) {
    if (s[i] == '%' && i + 2 < s.size()) {
      auto hex = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
      };
      int hi = hex(s[i + 1]), lo = hex(s[i + 2]);
      if (hi >= 0 && lo >= 0) {
        o.push_back((char)((hi << 4) | lo));
        i += 2;
        continue;
      }
    }
    o.push_back(s[i] == '+' ? ' ' : s[i]);
  }
  return o;
}

std::string HttpReq::param(const std::string& key) const {
  size_t pos = 0;
  while (pos <= query.size()) {
    size_t amp = query.find('&', pos);
    std::string kv = query.substr(pos, amp == std::string::npos ? std::string::npos : amp - pos);
    size_t eq = kv.find('=');
    std::string k = url_decode(kv.substr(0, eq));
    if (k == key) return eq == std::string::npos ? std::string() : url_decode(kv.substr(eq + 1));
    if (amp == std::string::npos) break;
    pos = amp + 1;
  }
  return std::string();
}

std::string HttpReq::header(const std::string& key) const {
  auto it = headers.find(to_lower(key));
  return it == headers.end() ? std::string() : it->second;
}

bool HttpReq::wants_websocket() const {
  auto it = headers.find("upgrade");
  return it != headers.end() && to_lower(it->second) == "websocket";
}

// ---- WebSocket 帧 ----
bool WsConn::send_text(const std::string& payload) { return send_binary(payload.data(), payload.size()); }

bool WsConn::send_binary(const char* data, size_t len) {
  if (closed_ || sock_ < 0) return false;
  uint8_t head[10];
  size_t hlen = 2;
  head[0] = 0x81;   // FIN + 文本（服务端不用掩码；二进制分片走同一 opcode 的旁路）
  if (len <= 125) {
    head[1] = (uint8_t)len;
  } else if (len <= 65535) {
    head[1] = 126;
    head[2] = (uint8_t)(len >> 8);
    head[3] = (uint8_t)(len & 0xFF);
    hlen = 4;
  } else {
    head[1] = 127;
    for (int i = 0; i < 8; ++i) head[2 + i] = (uint8_t)((uint64_t)len >> (56 - 8 * i));
    hlen = 10;
  }
  if (!send_all(sock_, (const char*)head, hlen)) {
    closed_ = true;
    return false;
  }
  if (!send_all(sock_, data, len)) {
    closed_ = true;
    return false;
  }
  return true;
}

bool WsConn::poll() {
  if (closed_ || sock_ < 0) return false;
  fd_set rf;
  FD_ZERO(&rf);
  FD_SET((int)sock_, &rf);
  timeval tv{0, 0};
#ifdef _WIN32
  if (::select(0, &rf, nullptr, nullptr, &tv) <= 0) return true;
#else
  if (::select((int)sock_ + 1, &rf, nullptr, nullptr, &tv) <= 0) return true;
#endif
  uint8_t buf[1024];
  int n = sock_recv(sock_, (char*)buf, sizeof(buf));
  if (n == -2) return true;   // EINTR：下次再读
  if (n <= 0) {
    closed_ = true;
    return false;
  }
  if (n >= 2) {
    const uint8_t op = buf[0] & 0x0F;
    if (op == 0x8) {   // close：回 close 并断开
      uint8_t closeframe[2] = {0x88, 0x00};
      send_all(sock_, (const char*)closeframe, 2);
      closed_ = true;
      return false;
    }
    if (op == 0x9) {   // ping → pong（回带同一负载）
      const uint8_t plen = buf[1] & 0x7F;
      uint8_t mask[4] = {0, 0, 0, 0};
      if (plen <= 125 && n >= 2 + 4 + (int)plen) {
        for (int i = 0; i < 4; ++i) mask[i] = buf[2 + i];
        std::string payload;
        for (int i = 0; i < plen; ++i) payload.push_back((char)(buf[6 + i] ^ mask[i % 4]));
        uint8_t head[2] = {(uint8_t)0x8A, plen};
        send_all(sock_, (const char*)head, 2);
        send_all(sock_, payload.data(), payload.size());
      }
    }
  }
  return true;
}

// ---- 服务器 ----
HttpServer::~HttpServer() {
  stop_.store(true);
  if (listen_ >= 0) {
#ifdef _WIN32
    ::closesocket((SOCKET)listen_);
#else
    ::shutdown((int)listen_, SHUT_RDWR);   // 唤醒阻塞在 accept 的线程
    ::close((int)listen_);
#endif
    listen_ = -1;
  }
  if (thread_.joinable()) thread_.join();
#ifdef _WIN32
  ::WSACleanup();
#endif
}

bool HttpServer::start(int port, const std::string& host) {
#ifdef _WIN32
  WSADATA wsa;
  if (::WSAStartup(MAKEWORD(2, 2), &wsa) != 0) return false;
#else
  ::signal(SIGPIPE, SIG_IGN);
#endif
  sock_t s = (sock_t)::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
  if (s == kInvalidSock) return false;
  int yes = 1;
  ::setsockopt(s, SOL_SOCKET, SO_REUSEADDR, (const char*)&yes, sizeof(yes));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons((uint16_t)port);
  addr.sin_addr.s_addr = ::inet_addr(host.c_str());
  if (::bind(s, (sockaddr*)&addr, sizeof(addr)) != 0) {
    close_sock((intptr_t)s);
    return false;
  }
  if (::listen(s, 32) != 0) {
    close_sock((intptr_t)s);
    return false;
  }
  listen_ = (intptr_t)s;
  port_ = port;
  thread_ = std::thread(&HttpServer::accept_loop, this);
  return true;
}

void HttpServer::accept_loop() {
  while (!stop_.load()) {
    sock_t c = (sock_t)::accept((sock_t)listen_, nullptr, nullptr);
    if (c == kInvalidSock) {
#ifndef _WIN32
      if (errno == EINTR) continue;
#endif
    }
    if (c == kInvalidSock) {
      if (stop_.load()) break;
      sleep_ms(10);
      continue;
    }
    set_nodelay((intptr_t)c);
    std::thread(&HttpServer::serve, this, (intptr_t)c).detach();
  }
}

bool HttpServer::upgrade(const HttpReq& req, intptr_t sock) {
  const std::string key = req.header("sec-websocket-key");
  if (key.empty()) return false;
  static const char* kGuid = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
  const std::string src = key + kGuid;
  Sha1 sha;
  sha.update((const uint8_t*)src.data(), src.size());
  uint8_t digest[20];
  sha.finish(digest);
  const std::string accept = b64_encode(digest, 20);
  std::string resp =
      "HTTP/1.1 101 Switching Protocols\r\n"
      "Upgrade: websocket\r\n"
      "Connection: Upgrade\r\n"
      "Sec-WebSocket-Accept: " + accept + "\r\n\r\n";
  if (!send_all(sock, resp.data(), resp.size())) return false;
  if (!ws_handler_) return false;
  WsConn conn;
  conn.sock_ = sock;
  ws_handler_(req, conn);
  close_sock(sock);   // 处理器返回即断开
  return true;
}

void HttpServer::serve(intptr_t sock) {
  // 1) 读取请求头
  std::string buf;
  char tmp[8192];
  size_t hdr_end = std::string::npos;
  while ((hdr_end = buf.find("\r\n\r\n")) == std::string::npos) {
    int n = sock_recv(sock, tmp, sizeof(tmp));
    if (n == -2) continue;
    if (n <= 0) {
      close_sock(sock);
      return;
    }
    buf.append(tmp, (size_t)n);
    if (buf.size() > (1 << 20)) {
      close_sock(sock);
      return;
    }
  }

  HttpReq req;
  {
    std::string head = buf.substr(0, hdr_end);
    size_t line_end = head.find("\r\n");
    std::string reqline = head.substr(0, line_end);
    size_t sp1 = reqline.find(' ');
    size_t sp2 = sp1 == std::string::npos ? std::string::npos : reqline.find(' ', sp1 + 1);
    if (sp1 == std::string::npos || sp2 == std::string::npos) {
      close_sock(sock);
      return;
    }
    req.method = reqline.substr(0, sp1);
    std::string target = reqline.substr(sp1 + 1, sp2 - sp1 - 1);
    size_t q = target.find('?');
    if (q != std::string::npos) {
      req.query = target.substr(q + 1);
      target = target.substr(0, q);
    }
    req.path = url_decode(target);

    size_t pos = line_end == std::string::npos ? head.size() : line_end + 2;
    while (pos < head.size()) {
      size_t e = head.find("\r\n", pos);
      std::string line = head.substr(pos, e == std::string::npos ? std::string::npos : e - pos);
      size_t c = line.find(':');
      if (c != std::string::npos) req.headers[to_lower(trim(line.substr(0, c)))] = trim(line.substr(c + 1));
      if (e == std::string::npos) break;
      pos = e + 2;
    }
  }

  // 2) 读请求体（Content-Length）
  req.body = buf.substr(hdr_end + 4);
  {
    size_t want = 0;
    const std::string cl = req.header("content-length");
    if (!cl.empty()) want = (size_t)std::strtoull(cl.c_str(), nullptr, 10);
    while (req.body.size() < want) {
      int n = sock_recv(sock, tmp, (int)std::min<size_t>(sizeof(tmp), want - req.body.size()));
      if (n == -2) continue;
      if (n <= 0) break;
      req.body.append(tmp, (size_t)n);
    }
  }

  // 3) WebSocket 升级
  if (req.wants_websocket()) {
    if (!upgrade(req, sock)) close_sock(sock);
    return;
  }

  // 4) 普通 HTTP
  HttpRes res;
  if (handler_) {
    try {
      handler_(req, res);
    } catch (const std::exception& e) {
      (void)e;
      res.send_json(std::string("{\"ok\":false,\"error\":\"内部错误\"}"), 500);
    }
  } else {
    res.send_json("{\"ok\":false,\"error\":\"no handler\"}", 404);
  }

  std::string out = "HTTP/1.1 " + std::to_string(res.status) + " " + status_text(res.status) + "\r\n";
  out += "Content-Type: " + res.content_type + "\r\n";
  out += "Content-Length: " + std::to_string(res.body.size()) + "\r\n";
  out += "Cache-Control: no-store\r\n";
  out += "Connection: close\r\n";
  for (const auto& h : res.headers) out += h.first + ": " + h.second + "\r\n";
  out += "\r\n";
  out += res.body;
  send_all(sock, out.data(), out.size());
  sock_shutdown_wr(sock);
  close_sock(sock);
}

}  // namespace wfsrv
