#include "timeline_native_gui.h"

#include <QCryptographicHash>
#include <QFileInfo>
#include <QProcess>

#ifdef TRS_HAVE_NATIVE_EMU
#include "capstone_rt.h"
#include "elf_image.h"
#include "run_context.h"
#include "timeline_cli.h"
#include "timeline_writer.h"

#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>

#include <chrono>
#include <mutex>
#include <new>
#include <thread>
#endif

QStringList timelineRunArgs(const QString& elf, const QString& fn, const QString& out, const QString& window,
                            const QString& target, const QString& userArgs, bool values) {
    QStringList args{elf, fn, "--out", out, "--window", window};
    if (target != "auto") args << "--target" << target;
    args << QProcess::splitCommand(userArgs);
    if (values) args << "--values";
    return args;
}

QString timelineUserArgsProblem(const QString& userArgs) {
    // Every long option either parser knows (the native one adds --cycles-only):
    // a prefix of a reserved one that is a prefix of no other option is it.
    static const QStringList reserved{"--out", "--cycles-only", "--list-functions", "--features", "--help"};
    static const QStringList others{"--arg",      "--buf",     "--target",  "--window",     "--set",
                                    "--legacy-window", "--refill", "--max-rows", "--mark", "--capture",
                                    "--trace",    "--host-dir", "--no-key",  "--max-replay", "--dep-bits",
                                    "--inline",   "--values"};
    const QString why = "%1 can't be given in Arguments: the dialog writes the timeline to its own file "
                        "and loads that.";
    for (const QString& t : QProcess::splitCommand(userArgs)) {
        if (t == "--") break;   // the rest are positionals
        if (t.startsWith("--")) {
            const QString name = t.section('=', 0, 0);
            if (name.size() < 3) continue;
            const auto prefixOf = [&](const QStringList& l) {
                for (const QString& o : l)
                    if (o.startsWith(name)) return o;
                return QString();
            };
            const QString r = prefixOf(reserved);
            if (r.isEmpty()) continue;
            if (reserved.contains(name) || prefixOf(others).isEmpty()) return why.arg(r);
        } else if (t.size() > 1 && t[0] == '-' && (t[1] == 'o' || t[1] == 'h')) {
            return why.arg(t[1] == 'o' ? "-o/--out" : "-h/--help");
        }
    }
    return {};
}

bool captureReplayWanted(const QString& emulatorMode, bool pythonReplays, bool nativeAcceptsReplay) {
    if (emulatorMode == "Native") return true;
    if (emulatorMode == "Auto") return pythonReplays || nativeAcceptsReplay;
    return pythonReplays;   // Python, or no native emulator
}

TimelineEmulatorPick pickTimelineEmulator(const QString& emulatorMode, bool nativeSupports) {
    if (emulatorMode == "Auto") return nativeSupports ? TimelineEmulatorPick::Native : TimelineEmulatorPick::Python;
    if (emulatorMode == "Native") return nativeSupports ? TimelineEmulatorPick::Native : TimelineEmulatorPick::Refuse;
    return TimelineEmulatorPick::Python;   // Python, or no native emulator
}

QString timelineEmulatorNote(const QString& emulator, const QString& fallbackWhy) {
    if (emulator.isEmpty()) return {};
    QString note = QString(", by the %1 emulator").arg(emulator);
    if (emulator == "Python" && !fallbackWhy.isEmpty())
        note += " (the built-in one can't do this run: " + fallbackWhy + ")";
    return note;
}

QString timelineCacheFile(const QString& dir, const QString& elf, const QString& fn, const QString& userArgs,
                          const QString& window, const QString& target, bool native) {
    QByteArray what = (userArgs.simplified() + '|' + window + '|' + target).toUtf8();
    if (native) what += "|native";
    return QString("%1/%2_%3_%4.timeline.csv")
        .arg(dir, QFileInfo(elf).completeBaseName(), fn,
             QString::fromLatin1(QCryptographicHash::hash(what, QCryptographicHash::Sha1).toHex().left(8)));
}

#ifdef TRS_HAVE_NATIVE_EMU
namespace {

std::vector<std::string> toStd(const QStringList& l) {
    std::vector<std::string> v;
    v.reserve(static_cast<size_t>(l.size()));
    for (const QString& s : l) v.push_back(s.toStdString());
    return v;
}

// One native emulation at a time in the process (memory: each holds a
// unicorn instance and its row store).
std::mutex& runMutex() {
    static std::mutex m;
    return m;
}

} // namespace

bool nativeTimelineAvailable(QString* why) {
    // Set here, on the GUI thread, before any job thread runs Emulator::init
    // (its setenv there then finds it set and changes nothing): setenv racing
    // getenv on another thread is unsafe.
    setenv("UC_IGNORE_REG_BREAK", "1", 0);
    std::string r;
    const bool ok = emu::nativeEmuAvailable(&r);
    if (why) *why = QString::fromStdString(r);
    return ok;
}

bool nativeTimelineSupports(const QStringList& args, QString& why) {
    emu::TimelineRequest req;
    std::string err;
    if (emu::parseTimelineArgs(toStd(args), req, err) != 0) {
        why = "error: " + QString::fromStdString(err);
        return false;
    }
    std::string w;
    if (!emu::supportsNatively(req, w)) {
        why = QString::fromStdString(w);
        return false;
    }
    return true;
}

NativeTimelineResult runNativeTimeline(const QStringList& args, const std::atomic<bool>* cancel,
                                       const std::function<void(const QString&)>& status,
                                       const std::function<void(int64_t, int64_t)>& progress) {
    NativeTimelineResult res;
    std::unique_lock<std::mutex> lock(runMutex(), std::defer_lock);
    bool told = false;
    while (!lock.try_lock()) {
        if (cancel && cancel->load()) {
            res.code = 1;
            res.cancelled = true;
            res.errors = "cancelled";
            return res;
        }
        if (status && !told) status("waiting for another native emulation to finish");
        told = true;
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    emu::RunContext ctx;
    std::string errs;
    if (status) ctx.status = [&](const std::string& s) { status(QString::fromStdString(s)); };
    // Python's stderr: every line, the error last
    auto addErr = [&](const std::string& s) {
        errs += s;
        errs += '\n';
    };
    if (progress) ctx.progress = progress;
    ctx.cancel = cancel;
    emu::TimelineRequest req;
    std::string err;
    if (emu::parseTimelineArgs(toStd(args), req, err) != 0) {
        res.code = 2;
        res.errors = "error: " + QString::fromStdString(err);
        return res;
    }
    std::string summary;
    emu::Status st;
    try {
        res.code = emu::runTimeline(req, ctx, summary, st, stdout);
    } catch (const std::bad_alloc&) {
        res.code = 1;
        res.errors = "Not enough memory to emulate this window: narrow it or lower --max-rows.";
        return res;
    }
    if (res.code == 0) {
        res.summary = QString::fromStdString(summary);
        return res;
    }
    if (st.code == emu::Status::Cancelled) {
        res.cancelled = true;
        addErr("cancelled");
    } else if (res.code == 2) {
        addErr("error: " + st.message);
    } else if (st.pyType == "SystemExit") {
        addErr(st.message);
    } else {
        addErr(st.pyType + ": " + st.message);
    }
    res.errors = QString::fromStdString(errs).trimmed();
    return res;
}

bool nativeListFunctions(const QString& elf, QStringList& names, QString& err) {
    // On the GUI thread: a FIFO or device would block or never end, so
    // regular files only (ElfImage::load checks the magic and the size).
    if (!QFileInfo(elf).isFile()) {
        err = elf + ": not a regular file";
        return false;
    }
    emu::ElfImage img;
    std::string j;
    try {
        std::string e;
        if (!emu::ElfImage::load(elf.toStdString(), img, e)) {
            err = QString::fromStdString(e);
            return false;
        }
        j = emu::listFunctionsJson(img);
    } catch (const std::bad_alloc&) {
        err = "not enough memory to read " + elf;
        return false;
    } catch (const std::exception& ex) {
        err = QString::fromUtf8(ex.what());
        return false;
    }
    const QJsonArray fns = QJsonDocument::fromJson(QByteArray::fromStdString(j)).array();
    names.clear();
    for (const auto& f : fns) {
        const QJsonObject o = f.toObject();
        if (o.value("size").toInt() > 0) names << o.value("name").toString();
    }
    return true;
}
#endif
