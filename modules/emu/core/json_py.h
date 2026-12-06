// A JSON value and writer with Python's json.dumps semantics: keys keep
// insertion order (dict), ensure_ascii escaping (\uXXXX, surrogate pairs),
// ints of any size the port carries (__int128), and both separator styles:
// compact (",", ":") as the timeline's meta line, default (", ", ": ") as
// the values sidecar's meta and --list-functions. sort_keys sorts every
// object by code point, as run_key and plan_identity need.
#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace emu::json {

class Value {
public:
    enum Kind { Null, Bool, Int, Str, Arr, Obj };

    Value() = default;
    Value(std::nullptr_t) {}
    Value(bool b) : k_(Bool), b_(b) {}
    Value(int v) : k_(Int), i_(v) {}
    Value(long v) : k_(Int), i_(v) {}
    Value(long long v) : k_(Int), i_(v) {}
    Value(unsigned v) : k_(Int), i_(v) {}
    Value(unsigned long v) : k_(Int), i_(v) {}
    Value(unsigned long long v) : k_(Int), i_(v) {}
    Value(__int128 v) : k_(Int), i_(v) {}
    Value(const char* s) : k_(Str), s_(s) {}
    Value(std::string s) : k_(Str), s_(std::move(s)) {}

    static Value array() { Value v; v.k_ = Arr; return v; }
    static Value object() { Value v; v.k_ = Obj; return v; }
    static Value strings(const std::vector<std::string>& v)
    {
        Value a = array();
        for (const auto& s : v)
            a.push(s);
        return a;
    }

    Kind kind() const { return k_; }
    bool isNull() const { return k_ == Null; }
    bool boolean() const { return b_; }
    __int128 integer() const { return i_; }
    const std::string& str() const { return s_; }
    const std::vector<Value>& items() const { return a_; }
    std::vector<Value>& items() { return a_; }
    const std::vector<std::pair<std::string, Value>>& members() const { return o_; }

    // Python truthiness (bool(x))
    bool truthy() const;

    Value& push(Value v) { a_.push_back(std::move(v)); return a_.back(); }
    // d[key] = v: replaces in place (the key keeps its position) or appends
    Value& set(const std::string& key, Value v);
    const Value* find(const std::string& key) const;
    Value* find(const std::string& key);
    bool has(const std::string& key) const { return find(key) != nullptr; }
    // d.setdefault(key, v)
    Value& setdefault(const std::string& key, Value v);

    bool operator==(const Value& o) const;
    bool operator!=(const Value& o) const { return !(*this == o); }

private:
    Kind k_ = Null;
    bool b_ = false;
    __int128 i_ = 0;
    std::string s_;
    std::vector<Value> a_;
    std::vector<std::pair<std::string, Value>> o_;
};

enum class Style { Compact, Default };

// json.dumps(v, separators=..., sort_keys=...), ensure_ascii on
std::string dumps(const Value& v, Style style, bool sortKeys = false);
// one string as json.dumps writes it (quoted, ensure_ascii)
std::string quote(const std::string& utf8);

} // namespace emu::json
