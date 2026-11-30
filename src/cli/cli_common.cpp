#include "cli_common.h"

#include <chrono>
#include <csignal>
#include <cstdio>
#include <unistd.h>

Args::Args(int argc, char** argv, int start, const std::set<std::string>& switches) {
    for (int i = start; i < argc; i++) {
        const std::string a = argv[i];
        if (a.size() < 3 || a.compare(0, 2, "--") != 0) { positional_.push_back(a); continue; }
        std::string name = a.substr(2), value;
        if (const auto eq = name.find('='); eq != std::string::npos) {
            value = name.substr(eq + 1);
            name.resize(eq);
        } else if (!switches.count(name) && i + 1 < argc
                   && (std::string(argv[i + 1]).compare(0, 2, "--") != 0)) {
            value = argv[++i];
        }
        values_.emplace_back(name, value);
    }
}

bool Args::has(const std::string& name) const {
    for (const auto& kv : values_) if (kv.first == name) return true;
    return false;
}

std::string Args::get(const std::string& name, const std::string& def) const {
    std::string out = def;
    for (const auto& kv : values_) if (kv.first == name) out = kv.second;
    return out;
}

std::vector<std::string> Args::getAll(const std::string& name) const {
    std::vector<std::string> out;
    for (const auto& kv : values_) if (kv.first == name) out.push_back(kv.second);
    return out;
}

std::atomic<bool> g_cancel{false};

void installCancelHandler() {
    std::signal(SIGINT, [](int) {
        if (g_cancel.exchange(true)) std::_Exit(130);   // a second Ctrl+C: stop now
    });
}

namespace {
bool quiet = false;
}

void setQuiet(bool q) { quiet = q; }

bool progress(const char* what, int64_t done, int64_t total) {
    if (g_cancel) return false;
    if (quiet || total <= 0) return true;
    static const bool tty = isatty(STDERR_FILENO);
    static std::string last_what;
    static int last_pct = -1;
    static auto last_t = std::chrono::steady_clock::now();
    const int pct = static_cast<int>(100 * done / total);
    if (last_what != what) { last_what = what; last_pct = -1; }
    const auto now = std::chrono::steady_clock::now();
    const bool finished = done >= total;
    if (tty) {
        if (!finished && pct == last_pct && now - last_t < std::chrono::milliseconds(200)) return true;
        std::fprintf(stderr, "\r%s: %3d%%%s", what, pct, finished ? "\n" : "");
    } else {
        if (!finished && pct / 10 == last_pct / 10) return true;
        std::fprintf(stderr, "%s: %d%%\n", what, pct);
    }
    std::fflush(stderr);
    last_pct = pct;
    last_t = now;
    return true;
}
