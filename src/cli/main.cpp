// trs-cli: trs-viewer's analyses without the GUI. docs/cli.md.
#include "cli_common.h"
#include "leakage_model.h"
#include "ta/dataset.h"
#include "ta/target.h"
#include "ta_cmd.h"
#include "npz.h"
#include "trs_file.h"

#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QString>

#include <algorithm>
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

int cmdInfo(const Args& args) {
    if (args.positional().empty()) { std::fputs("info: give a trace file or folder\n", stderr); return 2; }
    TrsFile f;
    std::string err;
    if (!ta::openTraces(args.positional(), f, err)) { std::fprintf(stderr, "info: %s\n", err.c_str()); return 1; }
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
            std::printf("  %-16s %-7s x %-5u at data byte %u\n", name.c_str(),
                        (std::string(p.is_unsigned && p.type != TrsParamType::BOOL ? "u" : "") + trsParamTypeName(p.type)).c_str(),
                        static_cast<unsigned>(p.count), static_cast<unsigned>(p.offset));
    }
    if (!f.openNotes().empty()) std::printf("notes    %s\n", f.openNotes().c_str());
    return 0;
}

// python: targets — the script's get_classes() over the traces' named labels.
bool runClassScript(const std::string& path, const TrsFile& file, const std::vector<int32_t>& traces,
                    ta::ScriptClasses& out, std::string& err) {
    QFile f(QString::fromStdString(path));
    if (!f.open(QIODevice::ReadOnly | QIODevice::Text)) { err = "cannot read " + path; return false; }
    const QString code = QString::fromUtf8(f.readAll());
    std::vector<LeakageModel::LabelArray> labels;
    for (const auto& [name, p] : file.header().param_map) {
        LeakageModel::LabelArray l;
        l.name = name;
        l.type = p.type;
        l.is_unsigned = p.is_unsigned;
        l.count = std::max<int>(1, p.count);
        l.data.resize(traces.size() * p.length);
        for (size_t t = 0; t < traces.size(); t++) {
            const auto d = file.readData(traces[t]);
            if (p.offset + p.length <= d.size())
                std::copy_n(d.begin() + p.offset, p.length, l.data.begin() + static_cast<int64_t>(t * p.length));
        }
        labels.push_back(std::move(l));
    }
    if (labels.empty()) {   // a file without names: its data bytes as "data"
        LeakageModel::LabelArray l;
        l.name = "data";
        l.count = std::max<int>(1, file.header().data_length);
        l.data.resize(traces.size() * static_cast<size_t>(l.count));
        for (size_t t = 0; t < traces.size(); t++) {
            const auto d = file.readData(traces[t]);
            std::copy_n(d.begin(), std::min<size_t>(d.size(), static_cast<size_t>(l.count)), l.data.begin() + static_cast<int64_t>(t * l.count));
        }
        labels.push_back(std::move(l));
    }
    return LeakageModel::classFunction(code, labels, static_cast<int>(traces.size()), out.classes, out.M, out.n_classes,
                                       out.names, err);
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
    if (cmd == "ta") {
        ta::setClassScript(&runClassScript);
        const int rc = taCommand(argc, argv, 2);
        LeakageModel::globalShutdown();
        return rc;
    }
    std::fprintf(stderr, "trs-cli: unknown command '%s'\n\n%s", cmd.c_str(), kUsage);
    return 2;
}
