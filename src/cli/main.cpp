// trs-cli: trs-viewer's analyses without the GUI. docs/cli.md.
#include "cli_common.h"
#include "npz.h"
#include "trs_file.h"

#include <QDir>
#include <QFileInfo>
#include <QString>

#include <cstdio>
#include <string>

#ifndef TRS_VERSION
#define TRS_VERSION "1.0.0"
#endif

namespace {

const char* kUsage =
    "usage: trs-cli <command> [options]\n"
    "\n"
    "commands:\n"
    "  info <file|folder|list.trslist>   traces, samples and per-trace labels\n"
    "  --version                         print the version\n"
    "\n"
    "See docs/cli.md.\n";

// A trace file, a capture folder, a .trslist or several files, as the GUI opens them.
bool openTraces(const std::vector<std::string>& inputs, TrsFile& f, std::string& err) {
    std::vector<std::string> paths;
    std::string list;
    for (const std::string& in : inputs) {
        const QString q = QString::fromStdString(in);
        if (QFileInfo(q).isDir()) {
            for (const QString& p : traceFilesInFolder(q)) paths.push_back(p.toStdString());
        } else if (q.endsWith(".trslist", Qt::CaseInsensitive)) {
            std::vector<std::string> listed;
            if (!readTraceList(in, listed, err)) return false;
            paths.insert(paths.end(), listed.begin(), listed.end());
            list = in;
        } else {
            paths.push_back(in);
        }
    }
    if (paths.empty()) { err = "No trace files found."; return false; }
    if (paths.size() == 1) return openTraceFile(f, paths.front(), err);
    return f.openCombined(paths, err, list, &openTraceFile);
}

int cmdInfo(const Args& args) {
    if (args.positional().empty()) { std::fputs("info: give a trace file or folder\n", stderr); return 2; }
    TrsFile f;
    std::string err;
    if (!openTraces(args.positional(), f, err)) { std::fprintf(stderr, "info: %s\n", err.c_str()); return 1; }
    const TrsHeader& h = f.header();
    static const char* coding[] = {"int8", "int16", "int32", "float32"};
    std::printf("traces   %d\nsamples  %d (%s)\ndata     %d bytes per trace\n", h.num_traces, h.num_samples,
                coding[static_cast<int>(h.sample_type)], h.data_length);
    for (const auto& p : f.parts())
        std::printf("part     %s  traces %d-%d\n", traceFileName(p.path).c_str(), p.first_trace,
                    p.first_trace + p.num_traces - 1);
    if (!h.param_map.empty()) {
        std::printf("labels\n");
        for (const auto& [name, p] : h.param_map)
            std::printf("  %-16s %-7s x %-5u at data byte %u\n", name.c_str(), trsParamTypeName(p.type),
                        static_cast<unsigned>(p.count), static_cast<unsigned>(p.offset));
    }
    if (!f.openNotes().empty()) std::printf("notes    %s\n", f.openNotes().c_str());
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2 || std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h") {
        std::fputs(kUsage, argc < 2 ? stderr : stdout);
        return argc < 2 ? 2 : 0;
    }
    const std::string cmd = argv[1];
    if (cmd == "--version") { std::printf("trs-cli %s\n", TRS_VERSION); return 0; }
    installCancelHandler();
    if (cmd == "info") return cmdInfo(Args(argc, argv, 2));
    std::fprintf(stderr, "trs-cli: unknown command '%s'\n\n%s", cmd.c_str(), kUsage);
    return 2;
}
