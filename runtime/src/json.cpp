#include "resonant/json.hpp"

#include <charconv>
#include <cstdio>

namespace resonant {

namespace {
struct Reader {
  std::string_view s;
  std::size_t i = 0;
  int deep = 0;
  [[noreturn]] void fail(const char *what) const {
    throw std::invalid_argument(std::string("JSON: ") + what + " at " + std::to_string(i));
  }
  void ws() {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) i++;
  }
  bool eat(char c) {
    ws();
    if (i < s.size() && s[i] == c) { i++; return true; }
    return false;
  }
  void expect(char c) {
    if (!eat(c)) fail("unexpected character");
  }
  bool word(std::string_view w) {
    if (s.substr(i, w.size()) != w) return false;
    i += w.size();
    return true;
  }
  static void utf8(std::string &o, unsigned cp) {
    if (cp < 0x80) o += char(cp);
    else if (cp < 0x800) { o += char(0xc0 | (cp >> 6)); o += char(0x80 | (cp & 0x3f)); }
    else if (cp < 0x10000) { o += char(0xe0 | (cp >> 12)); o += char(0x80 | ((cp >> 6) & 0x3f)); o += char(0x80 | (cp & 0x3f)); }
    else { o += char(0xf0 | (cp >> 18)); o += char(0x80 | ((cp >> 12) & 0x3f)); o += char(0x80 | ((cp >> 6) & 0x3f)); o += char(0x80 | (cp & 0x3f)); }
  }
  unsigned hex4() {
    if (i + 4 > s.size()) fail("short \\u escape");
    unsigned v = 0;
    for (int k = 0; k < 4; k++) {
      const char c = s[i++];
      v = v * 16 + unsigned(c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : c >= 'A' && c <= 'F' ? c - 'A' + 10 : (fail("bad \\u escape"), 0));
    }
    return v;
  }
  std::string string() {
    expect('"');
    std::string o;
    while (true) {
      if (i >= s.size()) fail("unterminated string");
      const char c = s[i++];
      if (c == '"') return o;
      if (c != '\\') { o += c; continue; }
      if (i >= s.size()) fail("unterminated escape");
      switch (const char e = s[i++]) {
        case '"': case '\\': case '/': o += e; break;
        case 'b': o += '\b'; break;
        case 'f': o += '\f'; break;
        case 'n': o += '\n'; break;
        case 'r': o += '\r'; break;
        case 't': o += '\t'; break;
        case 'u': {
          unsigned cp = hex4();
          if (cp >= 0xd800 && cp < 0xdc00 && s.substr(i, 2) == "\\u") {
            i += 2;
            const unsigned lo = hex4();
            cp = 0x10000 + ((cp - 0xd800) << 10) + (lo - 0xdc00);
          }
          utf8(o, cp);
          break;
        }
        default: fail("bad escape");
      }
    }
  }
  Json value() {
    if (++deep > 200) fail("nested too deeply");   // (no score needs ten; unlimited, it would run out of stack)
    Json v = one();
    deep--;
    return v;
  }
  Json one() {
    ws();
    if (i >= s.size()) fail("unexpected end");
    const char c = s[i];
    if (c == '{') {
      i++;
      Json::Object o;
      if (eat('}')) return o;
      do {
        ws();
        std::string k = string();
        expect(':');
        Json v = value();
        bool found = false;
        for (auto &kv : o)
          if (kv.first == k) { kv.second = std::move(v); found = true; break; }   // a repeated key: the last wins, in the first's place
        if (!found) o.emplace_back(std::move(k), std::move(v));
      } while (eat(','));
      expect('}');
      return o;
    }
    if (c == '[') {
      i++;
      Json::Array a;
      if (eat(']')) return a;
      do a.push_back(value());
      while (eat(','));
      expect(']');
      return a;
    }
    if (c == '"') return string();
    if (word("true")) return true;
    if (word("false")) return false;
    if (word("null")) return nullptr;
    const std::size_t start = i;
    if (i < s.size() && s[i] == '-') i++;
    while (i < s.size() && ((s[i] >= '0' && s[i] <= '9') || s[i] == '.' || s[i] == 'e' || s[i] == 'E' || s[i] == '+' || s[i] == '-')) i++;
    double d = 0;
    const auto r = std::from_chars(s.data() + start, s.data() + i, d);
    if (r.ec != std::errc() || r.ptr != s.data() + i || i == start) { i = start; fail("bad number"); }
    return d;
  }
};
}  // namespace

Json Json::parse(std::string_view text) {
  Reader r{text};
  Json v = r.value();
  r.ws();
  if (r.i != text.size()) r.fail("trailing characters");
  return v;
}

namespace {
void quote(std::string &o, const std::string &s) {
  o += '"';
  for (const char c : s) {
    switch (c) {
      case '"': o += "\\\""; break;
      case '\\': o += "\\\\"; break;
      case '\n': o += "\\n"; break;
      case '\r': o += "\\r"; break;
      case '\t': o += "\\t"; break;
      default:
        if (static_cast<unsigned char>(c) < 0x20) {
          char b[8];
          std::snprintf(b, sizeof b, "\\u%04x", unsigned(static_cast<unsigned char>(c)));
          o += b;
        } else o += c;
    }
  }
  o += '"';
}
}  // namespace

std::string Json::dump() const {
  std::string o;
  if (isNull()) o = "null";
  else if (isBool()) o = boolean() ? "true" : "false";
  else if (isNumber()) {
    const double d = number();
    if (!(d == d) || d - d != 0) return "null";
    char b[32];
    const auto r = std::to_chars(b, b + sizeof b, d);
    o.assign(b, r.ptr);
  } else if (isString()) quote(o, string());
  else if (isArray()) {
    o += '[';
    for (std::size_t i = 0; i < array().size(); i++) o += (i ? "," : "") + array()[i].dump();
    o += ']';
  } else {
    o += '{';
    bool first = true;
    for (const auto &[k, v] : object()) {
      if (!first) o += ',';
      first = false;
      quote(o, k);
      o += ':' + v.dump();
    }
    o += '}';
  }
  return o;
}

const Json *Json::get(std::string_view key) const {
  if (!isObject()) return nullptr;
  for (const auto &[k, v] : object())
    if (k == key) return &v;
  return nullptr;
}
std::optional<double> Json::num(std::string_view key) const {
  const Json *v = get(key);
  return v && v->isNumber() ? std::optional<double>(v->number()) : std::nullopt;
}
std::optional<std::string> Json::str(std::string_view key) const {
  const Json *v = get(key);
  return v && v->isString() ? std::optional<std::string>(v->string()) : std::nullopt;
}
bool Json::truthy(std::string_view key) const {
  const Json *v = get(key);
  if (!v || v->isNull()) return false;
  if (v->isBool()) return v->boolean();
  if (v->isNumber()) return v->number() != 0 && v->number() == v->number();
  if (v->isString()) return !v->string().empty();
  return true;
}

}  // namespace resonant
