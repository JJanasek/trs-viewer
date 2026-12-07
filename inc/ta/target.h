#pragma once
// What a template attack classifies: "variables" read from the per-trace
// labels, given as text specs ("lam:bits", "lam[3]:byte", "lam[0:4]:hw32",
// "inputs[0:256]:value[-3328..3328]"). One spec can give many variables (all
// 256 bits of a key); several specs are fitted together in one pass.

#include "trs_file.h"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace ta {

enum class Kind { Bits, Byte, LowK, Hw, Hw16, Hw32, Value, Python };
enum class Prior { Uniform, Binomial, Empirical };

// A target's own window ("lam:bits@+36000:+104000"): raw samples [lo, hi)
// counted from the --window start (relative, with +) or from the trace start.
struct TargetWindow {
    bool given = false, relative = true;
    int64_t lo = 0, hi = 0;
};

struct TargetSpec {
    std::string text;          // as given
    TargetWindow window;
    std::string source;        // a label name, or "data" for the raw data bytes
    int64_t sel_lo = 0, sel_hi = -1;   // [lo, hi) bytes of the label (elements for value); -1 = all
    Kind kind = Kind::Byte;
    int  k = 0;                // lowK's K
    int  bit_lo = 0, bit_hi = 8;   // bits: [lo, hi) bits of each selected byte (0 = least significant)
    int64_t v_lo = 0, v_hi = 0;// value's range (inclusive)
    std::string script;        // python: the script's path
};

// A class meaning: unknown label (the trace is left out).
constexpr uint16_t kUnknownClass = 0xFFFF;

struct Variable {
    std::string name;          // "lam.b37", "lam[3]", "lam.w0"
    int32_t n_classes = 0;
    std::vector<double> class_value;   // a number per class (for correlation scores)
    int64_t value_offset = 0;  // class c is the value c + value_offset (value kind)
    Prior prior = Prior::Uniform;
    int32_t spec = 0;          // index of its spec
    // class_value holds the actual value (bit, byte, element), so models over
    // the value's bits make sense; false for HW classes and Python classes.
    bool numeric = false;
    int elem_bits = 0;         // bits of the label element the value comes from (0 = unknown)
};

struct VariableSet {
    std::vector<TargetSpec> specs;
    std::vector<Variable> vars;
    // classes[t * vars.size() + v] for the traces it was built for, in order
    std::vector<uint16_t> classes;
};

bool parseTargetSpec(const std::string& text, TargetSpec& out, std::string& err);

// Classes from a user script ("python:file.py"): out n × M, n_classes per
// column (0 = 1 + the largest class), names (may be empty). Set by trs-cli,
// which embeds Python; the core itself has no Python.
struct ScriptClasses {
    std::vector<int64_t> classes;
    int M = 0;
    std::vector<int32_t> n_classes;
    std::vector<std::string> names;
};
using ClassScript = std::function<bool(const std::string& path, const TrsFile& file,
                                       const std::vector<int32_t>& traces, ScriptClasses& out, std::string& err)>;
void setClassScript(ClassScript fn);

// Splits "spec@+A:+B" (or "spec@A:B") into the spec and its window; a spec
// without one is returned whole.
bool splitTargetWindow(const std::string& text, std::string& spec, TargetWindow& w, std::string& err);

// The variables of the specs, and their class for each of `traces`.
bool buildVariables(const std::vector<std::string>& specs, const TrsFile& file,
                    const std::vector<int32_t>& traces, VariableSet& out, std::string& err);

// Variables only (no classes): what a model file needs to describe itself.
bool describeVariables(const std::vector<std::string>& specs, const TrsHeader& h,
                       VariableSet& out, std::string& err);

const char* priorName(Prior p);

// The bit index of a ":bits" variable's name ("r_prep.b61" -> 61, and *src
// = "r_prep" when given), -1 when the name doesn't end in ".b" and digits.
int64_t bitIndexOfName(const std::string& name, std::string* src = nullptr);

}  // namespace ta
