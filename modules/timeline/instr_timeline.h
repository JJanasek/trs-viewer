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

// How a row depends on a key bit, from the timeline's optional dep column
// (sca-sim-trace --dep-bits: the trace replayed with one ladder bit flipped).
// Ordered: a row with several takes the strongest.
enum class KeyDep : uint8_t { None = 0, Value = 1, Address = 2, Control = 3 };
// The strongest kind in a dep cell ("v62 a61" -> Address).
KeyDep keyDepOf(const QString& dep);
// A dep cell in words: "depends on bit 62 (value), bit 61 (address)"; empty
// for an empty cell.
QString depBits(const QString& dep);

struct InstrTimeline {
    struct Row {
        int64_t  cycle = 0;      // start, from the first recorded instruction
        int32_t  cycles = 1;     // how long it takes
        uint32_t pc = 0;
        uint32_t mnemonic = 0, operands = 0, function = 0, file = 0;   // into strings
        int32_t  call = 0;       // which call of the function (0 = first)
        int32_t  line = 0;       // source line, 0 = unknown
        InstrKind kind = InstrKind::Other;
        KeyDep   dep_kind = KeyDep::None;   // the strongest in dep
        uint32_t dep = 0;        // the dep column's cell, into strings (0 = none)
        uint32_t inlined = 0;    // the inline column: the function gcc inlined it from, into strings (0 = none)
    };
    std::vector<Row>     rows;
    std::vector<QString> strings;       // interned; strings[0] is ""
    QJsonObject          meta;          // the file's JSON header line
    int64_t              total_cycles = 0;
    bool                 dep_column = false;   // the file has a dep column
    // Rows [first, last) the emulator compared for a value or address
    // dependency (meta dep.rows: each flipped bit's own iteration). Empty
    // with a dep column = all of them (a file that doesn't say).
    std::vector<std::pair<int, int>> dep_ranges;
    bool dep_rows_given = false;   // meta dep.rows is there (empty: no row was compared)

    const QString& str(uint32_t i) const { return strings[i < strings.size() ? i : 0]; }
    // Whether the file says which rows depend on a key bit (the dep column).
    bool hasDep() const { return dep_column; }
    // Whether row `i` was compared for a dependency: outside the flipped
    // bits' iterations an empty dep cell means "not looked at", not "none".
    bool depTested(size_t row) const;
    // Row `i`'s dep cell in words (depBits), empty if none.
    QString depBits(uint32_t row) const { return row < rows.size() ? ::depBits(str(rows[row].dep)) : QString(); }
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

// The message for an emulator that failed: `crashed` (killed by a signal,
// `code` its number on Linux) is most likely the OOM killer, and says what to
// make smaller; else the end of its error output, or a note that it gave none.
QString emulatorFailureText(bool crashed, int code, const QString& errs);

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
// When the file has the emulator's exact heads for `period_fn` (meta
// "iterations", with "marks_for" naming the function), those are the
// boundaries instead: each iteration starts where the loop goes on after the
// trigger check (with `window_starts_iteration`, the first at row 0).
std::vector<int> iterationOfRows(const InstrTimeline& tl, uint32_t period_fn, bool window_starts_iteration);
// The first row of each iteration (iterationOfRows' boundaries), as rows.
std::vector<int> iterationHeads(const std::vector<int>& iter);
// The function that marks the iterations: among those called exactly
// `expected` times, the one whose calls cover the most cycles. 0 if none, or
// if two cover the same. The function of the emulator's exact heads (meta
// "iterations") when there are `expected` of them.
uint32_t guessPeriodFunction(const InstrTimeline& tl, int expected);
// The iterations g_sca_trig_first/last the timeline was emulated with (its
// meta "set", or "replay" for a replayed capture trace). False if it doesn't say.
bool timelineIterations(const InstrTimeline& tl, int& first, int& last);

enum class RankBy { Execution, Pc, SourceLine, Function };
// What a group is sorted by, over its per-iteration values: the best of them
// (a one-off spike or a misfit iteration can win), their median or the worst
// (a leak seen in every iteration is real; one that comes and goes may not be).
enum class RankAgg { Best, Median, Worst };

// Rows grouped by code location. best = the largest score of its rows, at
// best_row and raw sample peak; runs = its rows that got a score, above =
// those at or over the threshold; per_iter[k] = the best in iteration k (NaN
// if it didn't run there). per_iter is left empty for RankBy::Execution and
// the rows grouped by themselves (a run is in one iteration only) and when
// n_iter is 0.
struct RankGroup {
    int   best_row = -1;
    float best = 0;
    int64_t peak = -1;
    int   runs = 0, above = 0;
    std::vector<float> per_iter;
    std::vector<int>   per_iter_row;   // the row holding per_iter[k], -1 if none
    // What the groups are sorted by: best for RankAgg::Best and for groups
    // without per-iteration values, else the median or the smallest of them.
    float agg = 0;
    // Iterations it ran in (with a score) and those of them at or over the
    // threshold, counted when there are at least two iterations.
    int   iters_run = 0, iters_above = 0;
    // Whether any of its scored rows depends on a key bit by value, by
    // address or by control flow (the dep column; all false without it).
    bool  dep_v = false, dep_a = false, dep_c = false;
    bool  dep_tested = false;   // any of them was compared (InstrTimeline::depTested)
};
// The group key of row i for `by`: rows with the same key run the same code.
// The kind of key is in the top two bits, so a pc never meets a row index or a
// line; a row keyed by itself (Execution, or Pc without addresses) has none.
// have_pc = timelineHasPc(tl), passed in so a loop over rows asks once.
uint64_t rankKey(const InstrTimeline& tl, size_t row, RankBy by, bool have_pc);
// Whether any row has an address (an old CSV may have none).
bool timelineHasPc(const InstrTimeline& tl);
// Sorted by agg, then best, largest first; groups without a scored row are
// left out. SourceLine falls back to the pc for rows without a line; Pc to
// each row when the timeline has no addresses.
std::vector<RankGroup> rankGroups(const InstrTimeline& tl, const RowScores& s, RankBy by,
                                  const std::vector<int>& iter, int n_iter, float threshold,
                                  RankAgg agg = RankAgg::Best);
// The row running the same code as `row` in iteration iter[row] + delta: the
// same pc (the same file:line for SourceLine, the same function for
// Function), and when it runs several times in an iteration, the same
// occurrence (the k-th matches the k-th). -1 if there is none or `row` is in
// no iteration.
int siblingRow(const InstrTimeline& tl, const std::vector<int>& iter, int row, int delta, RankBy by);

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
// With a dep column: a key bit that changes the control flow (not
// constant-time), and a flip that patched nothing (meta dep.patched 0).
// `target` is the dialog's target choice (empty = not checked): a timeline
// whose meta cycle_flags say it was emulated with (or without) the pipeline
// refill on returns warns when the target here (a "-refill" target, or
// --refill in `args_line`) says otherwise.
// Fields the file's meta lacks are not checked, so old files give none.
QStringList checkTimeline(const InstrTimeline& tl, const QString& elf_sha256, const QString& function,
                          const QString& args_line, const QString& window, const TimelineMap& map,
                          int64_t trace_samples, double raw_offset, const QString& target = {});
// How many cycles after the trigger edge the timeline's cycle 0 runs, when
// the emulator measured it (meta lead_in.cycles, a replayed region 'full'
// capture: cmd_go raises the trigger, then calls). 0 when not said, and for
// a trigger window, whose cycle 0 already is the first instruction after
// the trigger.
double leadInCycles(const InstrTimeline& tl);
// The dialog's standing warning for a plot that doesn't know which raw sample
// its index 0 is (PlotWidget::axisPositionsKnown() false): the strip is then
// placed as if it were raw sample 0. Empty when the positions are known.
QString axisPositionWarning(bool positions_known);
// Whether the timeline was emulated with the pipeline refill on every write
// of the pc (meta cycle_flags.refill_on_pc_write; false for older files).
bool refillModel(const InstrTimeline& tl);

// One line on a replayed capture trace (meta "replay"): which trace, and
// whether the firmware's labels matched the capture's. Empty if not a replay.
QString replaySummary(const InstrTimeline& tl);

// --- Keeping the alignment ---

// Which saved mapping applies: the capture folder and what the timeline was
// emulated from (ELF hash, entry, arguments, cycle model, length), and the
// meta's cycle_flags when they turn on an opt-in switch (the refill on
// returns), so a mapping fitted under one model isn't restored for another.
// The CSV path stands in for an old file without a hash.
QString mappingKey(const QString& capture_dir, const InstrTimeline& tl, const QString& csv_path);
// Whether two capture folder paths name the same folder (as mappingKey keys
// it: canonical when it exists, absolute otherwise; two empty paths are the
// same "no capture"). The dialog keeps its anchors only while this holds.
bool sameCaptureDir(const QString& a, const QString& b);
// `latency_cycles` is the trigger latency the origin was set with (cycles
// from the firmware raising the trigger to the scope triggering), kept with
// the mapping so it comes back with it.
QJsonObject mappingToJson(const TimelineMap& map, double clock_mhz, double rate_msps, double latency_cycles = 0);
// False with `err` (and `map` unchanged) on missing or bad numbers, or anchors
// that run backwards. `latency_cycles`, if given, gets the saved latency (0
// for a mapping saved without one).
bool mappingFromJson(const QJsonObject& o, TimelineMap& map, double& clock_mhz, double& rate_msps, QString& err,
                     double* latency_cycles = nullptr);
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
// each later head is predicted, within ±search_frac of its distance from the
// last head found (at least 20 cycles, under half the heads' spacing), by
// normalised cross-correlation. The heads are fitted in order, each predicted
// by `map` with the heads found before it pinned (acceptFit), so the window
// stays about one iteration wide however many there are. `predicted` is
// still where `map` itself puts the head. The match is made on a block mean of
// about 4 samples a cycle first, then at full resolution around the best.
// With `head0`, head 0 is placed too rather than left where `map` puts it:
// the matches only say where the later heads are relative to head 0 (the
// template is head 0's own stretch), so a constant error in head 0 is carried
// by every fit and can't be seen in them. Head 0 is put where the anchor at or
// before it (else cycle 0 at map.origin) reaches with the fitted rate (the
// spacing from head 0 to the last accepted head), as if the device ran that
// much slower or faster from there on, and every fit moves with it; an anchor
// at head 0 keeps it there. `*head0` gets its place (sample; predicted = where
// `map` had it; ncc and coarse 1, second NaN), or `map`'s if nothing was fitted.
// Not a fix for a trigger latency: that offset is the same at cycle 0.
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
                                  double search_frac = 0.05, RepeatFit* head0 = nullptr);
// Whether a fit is good enough to pin: correlated, and clearly better than anywhere else.
inline bool acceptFit(const RepeatFit& f, double min_ncc = 0.6, double min_margin = 0.1) {
    // Without a second match to compare with (NaN), uniqueness wasn't shown: not accepted.
    return !std::isnan(f.sample) && !std::isnan(f.second) && f.ncc >= min_ncc && f.coarse - f.second >= min_margin;
}
