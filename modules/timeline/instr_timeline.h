#pragma once
// An instruction timeline: what the firmware ran at each clock cycle, one row
// per executed instruction, as written by sca-sim-trace
// (python -m scasim.timeline fw.elf FUNCTION --out x.timeline.csv).
// TimelineMap places cycles on the trace's sample axis.

#include <QJsonObject>
#include <QString>
#include <QStringList>

#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

enum class InstrKind : uint8_t { Other, Multiply, Load, Store, Branch, Alu };

// The kind of a Thumb/ARM mnemonic ("umaal" -> Multiply, "ldr.w" -> Load).
InstrKind classifyMnemonic(const QString& mnemonic);

struct InstrTimeline {
    struct Row {
        int64_t  cycle = 0;      // start, from the first recorded instruction
        int32_t  cycles = 1;     // how long it takes
        uint32_t pc = 0;
        uint32_t mnemonic = 0, operands = 0, function = 0, file = 0;   // into strings
        int32_t  call = 0;       // which call of the function (0 = first)
        int32_t  line = 0;       // source line, 0 = unknown
        InstrKind kind = InstrKind::Other;
    };
    std::vector<Row>     rows;
    std::vector<QString> strings;       // interned; strings[0] is ""
    QJsonObject          meta;          // the file's JSON header line
    int64_t              total_cycles = 0;

    const QString& str(uint32_t i) const { return strings[i < strings.size() ? i : 0]; }
    // The row running at `cycle`, or -1 outside the timeline.
    int rowAtCycle(double cycle) const;
    // Rows [first, last) of each run of one call of one function.
    std::vector<std::pair<int, int>> functionRuns() const;
    // Stepping from `row` by one (delta > 0 forward): to the next or previous
    // instruction, clamped to the ends; with `function`, to the first row of
    // the next or previous run (functionRuns); past the ends, the start of
    // the first or last run.
    // From row < 0: the first row going forward, the last going back.
    // -1 for an empty timeline.
    int stepRow(int row, int delta, bool function) const;
};

// Reads a timeline CSV. False with `err` set on a malformed file.
bool loadTimeline(const QString& path, InstrTimeline& out, QString& err);

// Cycle -> sample: origin + R * cycle, where R = sample rate / clock. With
// anchors (cycle, sample) the mapping goes through each of them, linearly in
// between, so the emulator's timing drift (a few % short on long windows)
// can be pinned out; beyond the outermost anchors it keeps the slope of the
// nearest pair (with one anchor: R).
struct TimelineMap {
    double samples_per_cycle = 1.0;
    double origin = 0.0;
    std::vector<std::pair<double, double>> anchors;   // sorted by cycle

    double sampleOf(double cycle) const;
    double cycleOf(double sample) const;
    // Adds (or moves) the anchor at `cycle`. False if it would make the
    // mapping run backwards (samples must grow with cycles).
    bool addAnchor(double cycle, double sample);
};

// What a capture folder says about how to emulate its window: a pico_capture
// folder (meta.json with the trigger region and iterations, labels.npz with
// the point) of the sca25519 firmware. Only the fields it could tell are set.
struct CaptureSetup {
    QString function;      // "crypto_scalarmult_curve25519" (…_base_… for a base-point capture)
    QString args;          // --capture DIR, or --buf … --set g_sca_trig_region=…
    QString window;        // "gate" when it only records some iterations
    QString platform;      // meta.json "platform", e.g. "CW308_SAM4S"
    QString hex;           // the firmware .hex found beside the capture, if any
    QString hex_note;      // why no .hex was taken (missing, or several to choose from)
    double  origin = std::numeric_limits<double>::quiet_NaN();     // presamples
    double  rate_msps = std::numeric_limits<double>::quiet_NaN();
    int     iter_first = -1, iter_last = -1;   // the ladder iterations recorded, -1 = not said
    QString summary;       // one line for the status label
};
// `dir` is the capture folder (or a file in it). False with `err` if it has
// no meta.json this understands. With `replay` (an sca-sim-trace that has
// scasim/replay.py) the arguments are `--capture DIR`: the emulator then runs
// exactly what one trace ran (its key, PRNG seed, point and the runs before
// it; the first trace marked ok unless --trace N is added) and checks its
// labels against labels.npz. Without, trace 0's point with the device's own
// key and PRNG state.
bool readCaptureSetup(const QString& dir, CaptureSetup& out, QString& err, bool replay = false);

// The trace `--trace N` in emulator arguments picks (-1: none, the first good
// one), and the arguments with it replaced by `--trace trace` (trace < 0: just
// removed). Only arguments that replay a capture (--capture) get one; the rest
// of the text, quoting included, is kept as it was.
int traceArg(const QString& args);
QString withTraceArg(const QString& args, int trace);

// Whether the ELF's loaded segments hold exactly the bytes of the Intel HEX
// image (the same build, whatever the file names say).
bool elfMatchesHex(const QString& elf, const QString& hex);

// --- Which instruction leaks: scoring a result curve against the timeline ---

// Each sample of a result curve credited to the one instruction that ran
// `lag_cycles` before it (a value shows a little after it is produced).
// score[row] = max |curve| over the samples given to the row, NaN if none
// (outside the curve, or shorter than a sample); peak[row] = the raw sample
// of that maximum, -1 if none. `raw_offset` = the raw sample of curve[0].
struct RowScores {
    std::vector<float>   score;
    std::vector<int64_t> peak;
};
RowScores scoreRows(const InstrTimeline& tl, const TimelineMap& map, const float* curve, int64_t n,
                    double raw_offset, double lag_cycles);

// Iterations of a repeated function (the ladder step): rows from one call of
// `period_fn` to the next are one iteration, numbered 0, 1, …; rows before
// the first call get -1. With `window_starts_iteration` (a gated window, which
// opens where an iteration starts), the boundaries move back by the distance
// from the window's start to the first call, on to the next row that begins a
// call, so code before the function in each iteration (the cswap before the
// ladder step) counts with it.
std::vector<int> iterationOfRows(const InstrTimeline& tl, uint32_t period_fn, bool window_starts_iteration);
// The first row of each iteration (iterationOfRows' boundaries), as rows.
std::vector<int> iterationHeads(const std::vector<int>& iter);
// The function that marks the iterations: among those called exactly
// `expected` times, the one whose calls cover the most cycles. 0 if none, or
// if two cover the same.
uint32_t guessPeriodFunction(const InstrTimeline& tl, int expected);
// The iterations g_sca_trig_first/last the timeline was emulated with (its
// meta "set", or "replay" for a replayed capture trace). False if it doesn't say.
bool timelineIterations(const InstrTimeline& tl, int& first, int& last);

enum class RankBy { Execution, Pc, SourceLine, Function };

// Rows grouped by code location. best = the largest score of its rows, at
// best_row and raw sample peak; runs = its rows that got a score, above =
// those at or over the threshold; per_iter[k] = the best in iteration k (NaN
// if it didn't run there).
struct RankGroup {
    int   best_row = -1;
    float best = 0;
    int64_t peak = -1;
    int   runs = 0, above = 0;
    std::vector<float> per_iter;
};
// Sorted by best, largest first; groups without a scored row are left out.
// SourceLine falls back to the pc for rows without a line; Pc to each row
// when the timeline has no addresses.
std::vector<RankGroup> rankGroups(const InstrTimeline& tl, const RowScores& s, RankBy by,
                                  const std::vector<int>& iter, int n_iter, float threshold);

// --- Is this the right timeline? ---

// SHA-256 of a file as lowercase hex, empty if it can't be read.
QString fileSha256(const QString& path);
// Why the timeline may not belong with what is set up now, one short sentence
// each: another build of the ELF (`elf_sha256`, empty = not checked), another
// function, other --set values or arguments (`args_line`, as typed), another
// window, a file cut short, or a timeline that doesn't fit the trace
// (`trace_samples` samples from raw sample `raw_offset`; 0 = not checked).
// A replayed capture trace (meta "replay") is checked against --capture /
// --trace in `args_line`, and warns when its labels didn't match the capture's.
// Fields the file's meta lacks are not checked, so old files give none.
QStringList checkTimeline(const InstrTimeline& tl, const QString& elf_sha256, const QString& function,
                          const QString& args_line, const QString& window, const TimelineMap& map,
                          int64_t trace_samples, double raw_offset);

// One line on a replayed capture trace (meta "replay"): which trace, and
// whether the firmware's labels matched the capture's. Empty if not a replay.
QString replaySummary(const InstrTimeline& tl);

// --- Keeping the alignment ---

// Which saved mapping applies: the capture folder and what the timeline was
// emulated from (ELF hash, entry, arguments, cycle model, length). The CSV
// path stands in for an old file without a hash.
QString mappingKey(const QString& capture_dir, const InstrTimeline& tl, const QString& csv_path);
QJsonObject mappingToJson(const TimelineMap& map, double clock_mhz, double rate_msps);
// False with `err` (and `map` unchanged) on missing or bad numbers, or anchors
// that run backwards.
bool mappingFromJson(const QJsonObject& o, TimelineMap& map, double& clock_mhz, double& rate_msps, QString& err);
// A JSON file of mappings by key. Reading a missing or broken file gives an
// empty object; saving keeps the `keep` most recently saved.
QJsonObject loadMapping(const QString& file, const QString& key);
bool saveMapping(const QString& file, const QString& key, QJsonObject mapping, int keep = 200);

// --- Fitting the iterations to the trace ---

// The cycles where the calls of `fn` begin (the heads of the iterations).
std::vector<int64_t> callStartCycles(const InstrTimeline& tl, uint32_t fn);

// Where the device really ran each later iteration. The iterations run the
// same constant-time code, so a mean trace repeats: the stretch of `ref` from
// head 0 (template_cycles long, as placed by `map`) is looked for near where
// `map` puts each later head, within ±search_frac of its distance from head 0
// (at least 20 cycles), by normalised cross-correlation — on a block mean of
// about 4 samples a cycle first, then at full resolution around the best.
// One entry per head after the first: sample = its raw sample (NaN if its
// window left the curve), ncc = the full-resolution correlation, coarse the
// block-mean one, second = the best block-mean one outside the main peak
// (as far as the correlation keeps falling either side; NaN if the window
// holds nothing else), a check that the match is unique.
struct RepeatFit {
    double cycle = 0, predicted = 0;
    double sample = std::numeric_limits<double>::quiet_NaN();
    double ncc = 0, coarse = 0, second = 0;
};
std::vector<RepeatFit> fitRepeats(const float* ref, int64_t n, double raw_offset, const TimelineMap& map,
                                  const std::vector<int64_t>& head_cycles, int64_t template_cycles,
                                  double search_frac = 0.05);
// Whether a fit is good enough to pin: correlated, and clearly better than anywhere else.
inline bool acceptFit(const RepeatFit& f, double min_ncc = 0.6, double min_margin = 0.1) {
    // Without a second match to compare with (NaN), uniqueness wasn't shown: not accepted.
    return !std::isnan(f.sample) && !std::isnan(f.second) && f.ncc >= min_ncc && f.coarse - f.second >= min_margin;
}
