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
    emu::ElfImage img;
    std::string e;
    if (!emu::ElfImage::load(elf.toStdString(), img, e)) {
        err = QString::fromStdString(e);
        return false;
    }
    const std::string j = emu::listFunctionsJson(img);
    const QJsonArray fns = QJsonDocument::fromJson(QByteArray::fromStdString(j)).array();
    names.clear();
    for (const auto& f : fns) {
        const QJsonObject o = f.toObject();
        if (o.value("size").toInt() > 0) names << o.value("name").toString();
    }
    return true;
}
#endif
