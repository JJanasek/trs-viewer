#include "json_py.h"

#include "py_compat.h"

#include <algorithm>
#include <cstdio>

namespace emu::json {

bool Value::truthy() const
{
    switch (k_) {
    case Null: return false;
    case Bool: return b_;
    case Int: return i_ != 0;
    case Str: return !s_.empty();
    case Arr: return !a_.empty();
    case Obj: return !o_.empty();
    }
    return false;
}

Value& Value::set(const std::string& key, Value v)
{
    for (auto& m : o_)
        if (m.first == key) {
            m.second = std::move(v);
            return m.second;
        }
    o_.emplace_back(key, std::move(v));
    return o_.back().second;
}

const Value* Value::find(const std::string& key) const
{
    for (const auto& m : o_)
        if (m.first == key)
            return &m.second;
    return nullptr;
}

Value* Value::find(const std::string& key)
{
    for (auto& m : o_)
        if (m.first == key)
            return &m.second;
    return nullptr;
}

Value& Value::setdefault(const std::string& key, Value v)
{
    if (Value* p = find(key))
        return *p;
    o_.emplace_back(key, std::move(v));
    return o_.back().second;
}

bool Value::operator==(const Value& o) const
{
    // Python equality: True == 1 holds there, but the port never mixes them
    if (k_ != o.k_)
        return false;
    switch (k_) {
    case Null: return true;
    case Bool: return b_ == o.b_;
    case Int: return i_ == o.i_;
    case Str: return s_ == o.s_;
    case Arr: return a_ == o.a_;
    case Obj: {
        if (o_.size() != o.o_.size())
            return false;
        for (const auto& m : o_) {
            const Value* p = o.find(m.first);
            if (!p || !(*p == m.second))
                return false;
        }
        return true;
    }
    }
    return false;
}

std::string quote(const std::string& s)
{
    std::string o = "\"";
    for (size_t i = 0; i < s.size(); ++i) {
        const auto c = static_cast<unsigned char>(s[i]);
        char b[16];
        if (c == '"') {
            o += "\\\"";
        } else if (c == '\\') {
            o += "\\\\";
        } else if (c == '\n') {
            o += "\\n";
        } else if (c == '\r') {
            o += "\\r";
        } else if (c == '\t') {
            o += "\\t";
        } else if (c == '\b') {
            o += "\\b";
        } else if (c == '\f') {
            o += "\\f";
        } else if (c >= 0x20 && c < 0x7f) {
            o += static_cast<char>(c);
        } else if (c < 0x80) {
            std::snprintf(b, sizeof(b), "\\u%04x", c);
            o += b;
        } else {
            // one UTF-8 sequence (the text is valid UTF-8: py::utf8Replace)
            const int extra = c >= 0xF0 ? 3 : c >= 0xE0 ? 2 : 1;
            uint32_t cp = c & (0x3F >> extra);
            for (int k = 0; k < extra && i + 1 < s.size(); ++k)
                cp = (cp << 6) | (static_cast<unsigned char>(s[++i]) & 0x3F);
            if (cp >= 0x10000) {
                cp -= 0x10000;
                std::snprintf(b, sizeof(b), "\\u%04x\\u%04x", 0xD800 + (cp >> 10), 0xDC00 + (cp & 0x3FF));
            } else {
                std::snprintf(b, sizeof(b), "\\u%04x", cp);
            }
            o += b;
        }
    }
    return o + "\"";
}

namespace {

void dump(const Value& v, std::string& o, const char* item, const char* kv, bool sortKeys)
{
    switch (v.kind()) {
    case Value::Null: o += "null"; return;
    case Value::Bool: o += v.boolean() ? "true" : "false"; return;
    case Value::Int: o += py::toString(v.integer()); return;
    case Value::Str: o += quote(v.str()); return;
    case Value::Arr: {
        o += '[';
        bool first = true;
        for (const Value& x : v.items()) {
            if (!first)
                o += item;
            first = false;
            dump(x, o, item, kv, sortKeys);
        }
        o += ']';
        return;
    }
    case Value::Obj: {
        std::vector<const std::pair<std::string, Value>*> ms;
        for (const auto& m : v.members())
            ms.push_back(&m);
        if (sortKeys)
            std::stable_sort(ms.begin(), ms.end(), [](auto* a, auto* b) { return a->first < b->first; });
        o += '{';
        bool first = true;
        for (const auto* m : ms) {
            if (!first)
                o += item;
            first = false;
            o += quote(m->first);
            o += kv;
            dump(m->second, o, item, kv, sortKeys);
        }
        o += '}';
        return;
    }
    }
}

} // namespace

std::string dumps(const Value& v, Style style, bool sortKeys)
{
    std::string o;
    if (style == Style::Compact)
        dump(v, o, ",", ":", sortKeys);
    else
        dump(v, o, ", ", ": ", sortKeys);
    return o;
}

} // namespace emu::json
