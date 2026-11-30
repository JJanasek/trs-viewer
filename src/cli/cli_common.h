#pragma once
// Shared helpers for trs-cli commands: flag parsing and progress output.

#include <atomic>
#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <vector>

// "--name value", "--name=value" and bare "--flag" switches from
// argv[start..argc); anything else is a positional argument. A flag may be
// given several times (getAll). Flags named in `switches` never take a value.
class Args {
public:
    Args(int argc, char** argv, int start, const std::set<std::string>& switches = {});

    bool        has(const std::string& name) const;
    std::string get(const std::string& name, const std::string& def = "") const;   // the last one given
    std::vector<std::string> getAll(const std::string& name) const;
    const std::vector<std::string>& positional() const { return positional_; }
    // Every flag in the given order, for mapping them onto config keys.
    const std::vector<std::pair<std::string, std::string>>& all() const { return values_; }

private:
    std::vector<std::pair<std::string, std::string>> values_;
    std::vector<std::string> positional_;
};

// Set by Ctrl+C (installCancelHandler); long runs check it through progress().
extern std::atomic<bool> g_cancel;
void installCancelHandler();

// A progress line on stderr: rewritten in place on a terminal, every 10 %
// otherwise. Returns false once cancelled. Off with setQuiet(true).
bool progress(const char* what, int64_t done, int64_t total);
void setQuiet(bool quiet);
