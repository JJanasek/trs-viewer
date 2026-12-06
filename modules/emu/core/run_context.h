// What a native run gets from its caller (GUI job or CLI tool).
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>

namespace emu {

struct RunContext {
    std::function<void(const std::string&)> status;     // = Python's stderr progress lines
    std::function<void(int64_t, int64_t)> progress;     // rows recorded / pre-runs done
    const std::atomic<bool>* cancel = nullptr;
    size_t memory_budget = 0;                           // bytes for the row store, 0 = 40 % of available

    bool cancelled() const { return cancel && cancel->load(std::memory_order_relaxed); }
};

// Result of a run: ok, an error with Python's text, or cancelled.
struct Status {
    enum Code { Ok, Error, Cancelled } code = Ok;
    std::string message;
    // the Python exception class that carries this text (the CLI prints
    // "<pyType>: <message>" as the traceback's last line)
    std::string pyType = "RuntimeError";

    static Status ok() { return {}; }
    static Status error(std::string m, std::string type = "RuntimeError")
    {
        return {Error, std::move(m), std::move(type)};
    }
    static Status cancelled() { return {Cancelled, "cancelled", {}}; }
    explicit operator bool() const { return code == Ok; }
};

} // namespace emu
