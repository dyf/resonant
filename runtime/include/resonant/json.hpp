// A small JSON reader for scores (docs/headless.md) and settings: objects keep their keys' order, as JavaScript's
// do (a score's settings apply in order), and numbers parse to the double JSON.parse gives (std::from_chars:
// correctly rounded).
#pragma once
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace resonant {

class Json {
 public:
  using Array = std::vector<Json>;
  using Object = std::vector<std::pair<std::string, Json>>;
  Json() = default;
  Json(std::nullptr_t) {}
  Json(bool b) : v_(b) {}
  Json(double d) : v_(d) {}
  Json(std::string s) : v_(std::move(s)) {}
  Json(Array a) : v_(std::make_shared<Array>(std::move(a))) {}
  Json(Object o) : v_(std::make_shared<Object>(std::move(o))) {}

  static Json parse(std::string_view text);
  /** As JSON text (numbers in the shortest form that reads back to the same double; NaN and infinities: null). */
  std::string dump() const;

  bool isNull() const { return std::holds_alternative<std::monostate>(v_); }
  bool isBool() const { return std::holds_alternative<bool>(v_); }
  bool isNumber() const { return std::holds_alternative<double>(v_); }
  bool isString() const { return std::holds_alternative<std::string>(v_); }
  bool isArray() const { return std::holds_alternative<std::shared_ptr<Array>>(v_); }
  bool isObject() const { return std::holds_alternative<std::shared_ptr<Object>>(v_); }

  bool boolean() const { return std::get<bool>(v_); }
  double number() const { return std::get<double>(v_); }
  const std::string &string() const { return std::get<std::string>(v_); }
  const Array &array() const { return *std::get<std::shared_ptr<Array>>(v_); }
  const Object &object() const { return *std::get<std::shared_ptr<Object>>(v_); }

  /** A member (nullptr: none, or not an object). */
  const Json *get(std::string_view key) const;
  /** A member that is a number (nothing otherwise). */
  std::optional<double> num(std::string_view key) const;
  std::optional<std::string> str(std::string_view key) const;
  /** JavaScript truthiness of a member (missing: false). */
  bool truthy(std::string_view key) const;

 private:
  std::variant<std::monostate, bool, double, std::string, std::shared_ptr<Array>, std::shared_ptr<Object>> v_;
};

}  // namespace resonant
