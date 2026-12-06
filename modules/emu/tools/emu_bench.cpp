// trs-emu-bench: the native port of the scratchpad's gen_cyclebench_ref.py
// (cycle-model conformance vectors, "ref9").
//
//   trs-emu-bench OUT.json [ELF] [--variants a,b,...]
//
// Writes {variant: {snippet: [[pc, cycles, skipped, mnemonic], ...]}} with
// Python's compact separators and prints the per-variant cycle totals as
// Python prints its dict. ELF defaults to
// ~/sca/sca-sim-trace/firmware/cyclebench/cyclebench-CW308_SAM4S.elf.
#include "cyclebench.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace emu;

int main(int argc, char** argv)
{
    std::vector<std::string> pos;
    std::vector<std::string> variants = cyclebenchVariants();
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--variants" && i + 1 < argc) {
            variants.clear();
            std::stringstream ss(argv[++i]);
            std::string v;
            while (std::getline(ss, v, ','))
                if (!v.empty())
                    variants.push_back(v);
        } else {
            pos.push_back(a);
        }
    }
    if (pos.empty() || pos.size() > 2) {
        std::fprintf(stderr, "usage: %s OUT.json [ELF] [--variants a,b,...]\n", argv[0]);
        return 2;
    }
    std::string elf = pos.size() > 1 ? pos[1] : std::string();
    if (elf.empty()) {
        const char* home = std::getenv("HOME");
        elf = std::string(home ? home : "") + "/sca/sca-sim-trace/firmware/cyclebench/cyclebench-CW308_SAM4S.elf";
    }
    ElfImage img;
    std::string err;
    if (!ElfImage::load(elf, img, err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    std::string json = "{", totals = "{";
    int rc = 0;
    bool first = true;
    for (const std::string& v : variants) {
        std::vector<BenchSnippet> snips;
        if (!runCyclebench(img, v, snips, err)) {
            std::fprintf(stderr, "%s: %s (skipped)\n", v.c_str(), err.c_str());
            rc = 1;
            continue;
        }
        int64_t total = 0;
        for (const auto& s : snips)
            for (const auto& r : s.rows)
                total += r.cycles;
        json += (first ? "" : ",") + jsonString(v) + ":" + cyclebenchJson(snips);
        totals += (first ? "'" : ", '") + v + "': " + std::to_string(total);
        first = false;
    }
    json += "}";
    totals += "}";
    std::ofstream f(pos[0], std::ios::binary);
    f << json;
    if (!f) {
        std::fprintf(stderr, "cannot write %s\n", pos[0].c_str());
        return 1;
    }
    std::printf("%s\n", totals.c_str());
    return rc;
}
