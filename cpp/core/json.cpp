#include "core/json.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <sstream>

#include "wf/path_util.h"

namespace wf {

Json* Json::get(const std::string& key) {
  if (type != Type::Object) return nullptr;
  auto it = obj.find(key);
  return it == obj.end() ? nullptr : &it->second;
}

Json* Json::at(size_t index) {
  if (type != Type::Array || index >= arr.size()) return nullptr;
  return &arr[index];
}

const Json* Json::get(const std::string& key) const {
  if (type != Type::Object) return nullptr;
  auto it = obj.find(key);
  return it == obj.end() ? nullptr : &it->second;
}

const Json* Json::at(size_t index) const {
  if (type != Type::Array || index >= arr.size()) return nullptr;
  return &arr[index];
}

std::string Json::as_string(const std::string& def) const {
  return type == Type::String ? str : def;
}

double Json::as_number(double def) const {
  if (type == Type::Number) return num;
  if (type == Type::Bool) return b ? 1.0 : 0.0;
  if (type == Type::String) {
    char* end = nullptr;
    double v = std::strtod(str.c_str(), &end);
    if (end && *end == '\0' && end != str.c_str()) return v;
  }
  return def;
}

bool Json::as_bool(bool def) const {
  if (type == Type::Bool) return b;
  if (type == Type::Number) return num != 0.0;
  if (type == Type::String) {
    std::string s = str;
    for (auto& c : s) c = (char)std::tolower((unsigned char)c);
    if (s == "true" || s == "1" || s == "yes" || s == "on") return true;
    if (s == "false" || s == "0" || s == "no" || s == "off") return false;
  }
  return def;
}

std::string Json::scalar_string() const {
  char buf[64];
  switch (type) {
    case Type::String: return str;
    case Type::Bool:   return b ? "true" : "false";
    case Type::Number: {
      double rounded = std::floor(num);
      if (std::fabs(num - rounded) < 1e-9 && std::fabs(num) < 9.0e15) {
        std::snprintf(buf, sizeof(buf), "%lld", (long long)rounded);
      } else {
        std::snprintf(buf, sizeof(buf), "%.10g", num);
      }
      return buf;
    }
    default: return "";
  }
}

namespace {

struct Parser {
  const std::string& s;
  size_t i = 0;
  std::string err;

  explicit Parser(const std::string& text) : s(text) {}

  bool fail(const std::string& msg) {
    if (err.empty()) {
      std::ostringstream os;
      os << "JSON 解析失败(" << msg << ")，位置 " << i;
      err = os.str();
    }
    return false;
  }

  void ws() {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
  }

  bool parse_value(Json& out) {
    ws();
    if (i >= s.size()) return fail("内容意外结束");
    char c = s[i];
    if (c == '{') return parse_object(out);
    if (c == '[') return parse_array(out);
    if (c == '"') {
      out.type = Json::Type::String;
      return parse_string(out.str);
    }
    if (s.compare(i, 4, "true") == 0) { i += 4; out.type = Json::Type::Bool; out.b = true; return true; }
    if (s.compare(i, 5, "false") == 0) { i += 5; out.type = Json::Type::Bool; out.b = false; return true; }
    if (s.compare(i, 4, "null") == 0) { i += 4; out.type = Json::Type::Null; return true; }
    return parse_number(out);
  }

  bool parse_object(Json& out) {
    out.type = Json::Type::Object;
    ++i;  // '{'
    ws();
    if (i < s.size() && s[i] == '}') { ++i; return true; }
    while (true) {
      ws();
      if (i >= s.size() || s[i] != '"') return fail("对象键必须是字符串");
      std::string key;
      if (!parse_string(key)) return false;
      ws();
      if (i >= s.size() || s[i] != ':') return fail("对象键后缺少 ':'");
      ++i;
      Json val;
      if (!parse_value(val)) return false;
      out.obj[key] = std::move(val);
      ws();
      if (i >= s.size()) return fail("对象未闭合");
      if (s[i] == ',') { ++i; continue; }
      if (s[i] == '}') { ++i; return true; }
      return fail("对象中期望 ',' 或 '}'");
    }
  }

  bool parse_array(Json& out) {
    out.type = Json::Type::Array;
    ++i;  // '['
    ws();
    if (i < s.size() && s[i] == ']') { ++i; return true; }
    while (true) {
      Json val;
      if (!parse_value(val)) return false;
      out.arr.push_back(std::move(val));
      ws();
      if (i >= s.size()) return fail("数组未闭合");
      if (s[i] == ',') { ++i; continue; }
      if (s[i] == ']') { ++i; return true; }
      return fail("数组中期望 ',' 或 ']'");
    }
  }

  bool parse_string(std::string& out) {
    ++i;  // '"'
    out.clear();
    while (i < s.size()) {
      char c = s[i++];
      if (c == '"') return true;
      if (c != '\\') { out.push_back(c); continue; }
      if (i >= s.size()) return fail("转义符不完整");
      char e = s[i++];
      switch (e) {
        case '"': out.push_back('"'); break;
        case '\\': out.push_back('\\'); break;
        case '/': out.push_back('/'); break;
        case 'b': out.push_back('\b'); break;
        case 'f': out.push_back('\f'); break;
        case 'n': out.push_back('\n'); break;
        case 'r': out.push_back('\r'); break;
        case 't': out.push_back('\t'); break;
        case 'u': {
          // \uXXXX 简单转 UTF-8（仅处理平面内常见码点）
          if (i + 4 > s.size()) return fail("\\u 转义不完整");
          unsigned cp = 0;
          for (int k = 0; k < 4; ++k) {
            char h = s[i + k];
            cp <<= 4;
            if (h >= '0' && h <= '9') cp |= (unsigned)(h - '0');
            else if (h >= 'a' && h <= 'f') cp |= (unsigned)(h - 'a' + 10);
            else if (h >= 'A' && h <= 'F') cp |= (unsigned)(h - 'A' + 10);
            else return fail("\\u 转义含非法字符");
          }
          i += 4;
          if (cp < 0x80) {
            out.push_back((char)cp);
          } else if (cp < 0x800) {
            out.push_back((char)(0xC0 | (cp >> 6)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
          } else {
            out.push_back((char)(0xE0 | (cp >> 12)));
            out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
          }
          break;
        }
        default: return fail("未知转义符");
      }
    }
    return fail("字符串未闭合");
  }

  bool parse_number(Json& out) {
    size_t start = i;
    if (i < s.size() && (s[i] == '-' || s[i] == '+')) ++i;
    while (i < s.size() && ((s[i] >= '0' && s[i] <= '9') || s[i] == '.' || s[i] == 'e' ||
                            s[i] == 'E' || s[i] == '+' || s[i] == '-')) {
      // 指数符号只在 e/E 后允许出现一次，这里简单按字符集扫描
      ++i;
    }
    if (i == start) return fail("无法识别的值");
    std::string token = s.substr(start, i - start);
    char* end = nullptr;
    double v = std::strtod(token.c_str(), &end);
    if (!end || *end != '\0') return fail("非法数字: " + token);
    out.type = Json::Type::Number;
    out.num = v;
    return true;
  }
};

}  // namespace

bool Json::parse(const std::string& text, Json& out, std::string& err) {
  // 去掉 UTF-8 BOM
  std::string body = text;
  if (body.size() >= 3 && (unsigned char)body[0] == 0xEF && (unsigned char)body[1] == 0xBB &&
      (unsigned char)body[2] == 0xBF) {
    body.erase(0, 3);
  }
  Parser p(body);
  out = Json();
  if (!p.parse_value(out)) {
    err = p.err;
    return false;
  }
  p.ws();
  if (p.i != body.size()) {
    err = "JSON 末尾有多余内容，位置 " + std::to_string(p.i);
    return false;
  }
  return true;
}

bool Json::parse_file(const std::string& path, Json& out, std::string& err) {
  std::FILE* fp = open_file_utf8(path, "rb");
  if (!fp) {
    err = "无法打开配置文件: " + path;
    return false;
  }
  std::string text;
  char buf[8192];
  size_t n = 0;
  while ((n = std::fread(buf, 1, sizeof(buf), fp)) > 0) text.append(buf, n);
  std::fclose(fp);
  return parse(text, out, err);
}

namespace {

std::string escape_json_str(const std::string& s) {
  std::string o;
  o.reserve(s.size() + 8);
  for (unsigned char c : s) {
    switch (c) {
      case '"': o += "\\\""; break;
      case '\\': o += "\\\\"; break;
      case '\n': o += "\\n"; break;
      case '\r': o += "\\r"; break;
      case '\t': o += "\\t"; break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", c);
          o += buf;
        } else {
          o.push_back((char)c);
        }
    }
  }
  return o;
}

void dump_value(const Json& j, std::string& out, int indent, int depth) {
  auto pad = [&](int d) {
    if (indent >= 0) {
      out.push_back('\n');
      out.append((size_t)d * (size_t)indent, ' ');
    }
  };
  switch (j.type) {
    case Json::Type::Null: out += "null"; break;
    case Json::Type::Bool: out += j.b ? "true" : "false"; break;
    case Json::Type::Number: {
      char buf[64];
      if (j.num == (double)(long long)j.num && std::abs(j.num) < 1e15) {
        std::snprintf(buf, sizeof(buf), "%lld", (long long)j.num);
      } else {
        std::snprintf(buf, sizeof(buf), "%.10g", j.num);
      }
      out += buf;
      break;
    }
    case Json::Type::String:
      out.push_back('"');
      out += escape_json_str(j.str);
      out.push_back('"');
      break;
    case Json::Type::Array: {
      if (j.arr.empty()) { out += "[]"; break; }
      out.push_back('[');
      for (size_t i = 0; i < j.arr.size(); ++i) {
        if (i) out.push_back(',');
        pad(depth + 1);
        dump_value(j.arr[i], out, indent, depth + 1);
      }
      pad(depth);
      out.push_back(']');
      break;
    }
    case Json::Type::Object: {
      if (j.obj.empty()) { out += "{}"; break; }
      out.push_back('{');
      bool first = true;
      for (const auto& kv : j.obj) {
        if (!first) out.push_back(',');
        first = false;
        pad(depth + 1);
        out.push_back('"');
        out += escape_json_str(kv.first);
        out += "\":";
        if (indent >= 0) out.push_back(' ');
        dump_value(kv.second, out, indent, depth + 1);
      }
      pad(depth);
      out.push_back('}');
      break;
    }
  }
}

}  // namespace

std::string Json::dump(int indent) const {
  std::string out;
  dump_value(*this, out, indent, 0);
  return out;
}

}  // namespace wf
