// 迷你 JSON 解析器（仅用于读取流水线配置与参数，无第三方依赖）
#pragma once

#include <map>
#include <string>
#include <vector>

namespace wf {

struct Json {
  enum class Type { Null, Bool, Number, String, Array, Object };

  Type type = Type::Null;
  bool b = false;
  double num = 0.0;
  std::string str;
  std::vector<Json> arr;
  std::map<std::string, Json> obj;

  bool is_object() const { return type == Type::Object; }
  bool is_array() const { return type == Type::Array; }
  bool is_string() const { return type == Type::String; }
  bool is_number() const { return type == Type::Number; }
  bool is_bool() const { return type == Type::Bool; }

  // 对象取键（不存在返回 nullptr）
  const Json* get(const std::string& key) const;
  Json* get(const std::string& key);
  // 数组取下标（越界返回 nullptr）
  const Json* at(size_t index) const;
  Json* at(size_t index);

  std::string as_string(const std::string& def = "") const;
  double as_number(double def = 0.0) const;
  bool as_bool(bool def = false) const;

  // 标量转字符串（参数值归一化用：整数不带小数点，布尔为 true/false）
  std::string scalar_string() const;

  static bool parse(const std::string& text, Json& out, std::string& err);
  static bool parse_file(const std::string& path, Json& out, std::string& err);

  // 序列化为 JSON 文本（indent < 0 紧凑输出；否则按该缩进美化）
  std::string dump(int indent = -1) const;
};

// 构造快捷函数
inline Json jstr(const std::string& s) { Json j; j.type = Json::Type::String; j.str = s; return j; }
inline Json jnum(double v) { Json j; j.type = Json::Type::Number; j.num = v; return j; }
inline Json jbool(bool b) { Json j; j.type = Json::Type::Bool; j.b = b; return j; }
inline Json jnull() { return Json(); }
inline Json jobj() { Json j; j.type = Json::Type::Object; return j; }
inline Json jarr() { Json j; j.type = Json::Type::Array; return j; }

}  // namespace wf
