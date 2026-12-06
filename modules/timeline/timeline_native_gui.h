// The timeline dialog's emulator runs, apart from its widgets: the argument
// list it hands sca-sim-trace (`python -m scasim.timeline ...`), the cache
// file name, and, when the native emulator is built in (modules/emu,
// TRS_HAVE_NATIVE_EMU), the same run done natively in this process.
// Kept free of widgets so a test can run exactly what the dialog runs.
#pragma once

#include <QString>
#include <QStringList>

#include <atomic>
#include <cstdint>
#include <functional>

// The arguments after "-m scasim.timeline": ELF FN --out OUT --window W
// [--target T] <the user's arguments> [--values].
QStringList timelineRunArgs(const QString& elf, const QString& fn, const QString& out, const QString& window,
                            const QString& target, const QString& userArgs, bool values);

// <dir>/<elf base>_<fn>_<sha1(args|window|target[|native])[:8]>.timeline.csv:
// named for what it emulates, so other arguments keep their own file, and a
// native run never takes the place of a Python one (they can be compared).
QString timelineCacheFile(const QString& dir, const QString& elf, const QString& fn, const QString& userArgs,
                          const QString& window, const QString& target, bool native);

#ifdef TRS_HAVE_NATIVE_EMU
// Whether the native emulator works in this process (its capstone loads).
bool nativeTimelineAvailable(QString* why = nullptr);

// Whether these arguments (as timelineRunArgs builds them) run natively;
// otherwise why names what needs the Python emulator (or the usage error).
bool nativeTimelineSupports(const QStringList& args, QString& why);

struct NativeTimelineResult {
    int code = 0;              // as the Python process: 0, 1 (an error) or 2 (usage)
    bool cancelled = false;    // stopped: no file was written
    QString summary;           // "<N> instructions, <C> cycles (...)" on success
    QString errors;            // what Python would have printed on stderr (last line: the error)
};

// The run, on the calling thread (a job's worker). Native runs go one at a
// time in the process; a run waiting for another one still sees cancel.
NativeTimelineResult runNativeTimeline(const QStringList& args, const std::atomic<bool>* cancel,
                                       const std::function<void(const QString&)>& status,
                                       const std::function<void(int64_t, int64_t)>& progress);

// --list-functions natively: the sized functions' names (what the picker
// offers). false with err when the ELF can't be read.
bool nativeListFunctions(const QString& elf, QStringList& names, QString& err);
#endif
