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
#include <memory>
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

// What each row wrote, from the emulator's values sidecar (sca-sim-trace
// --values: x.timeline.values.npz beside x.timeline.csv; the format is in
// docs/features/instruction-timeline.md). Kept apart from the rows so a
// timeline without one costs nothing, and Row stays small. Per-row vectors
// have one entry per row; the beat and register-write tables are sorted by row.
struct TimelineValues {
    static constexpr uint16_t kNone = 0xFFFF;   // hw / hd of a row that wrote nothing
    std::vector<int16_t>  reg, reg2;        // destination registers, into reg_names (-1: none)
    std::vector<uint32_t> val, prev;        // reg's value after and before the write
    std::vector<uint32_t> val2, prev2;      // reg2's (empty when the file has no reg2)
    std::vector<uint8_t>  access;           // the last bus beat: 0 none, 1 load, 2 store
    std::vector<uint32_t> addr, data;
    std::vector<uint16_t> hw, hd;           // Hamming weight / distance of what it wrote
    // Every bus beat (push/pop/ldm/stm have several) and every register write;
    // empty when the file has none.
    std::vector<int32_t>  beat_row;
    std::vector<uint8_t>  beat_access;
    std::vector<uint32_t> beat_addr, beat_data;
    std::vector<int32_t>  rw_row;
    std::vector<int16_t>  rw_reg;
    std::vector<uint32_t> rw_val, rw_prev;
    QStringList reg_names;

    size_t rows() const { return hw.size(); }
    QString regName(int16_t r) const {
        return r >= 0 && r < reg_names.size() ? reg_names[r] : QString("?");
    }
};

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
    // The values sidecar, when one was found and matched (attachTimelineValues);
    // null otherwise. Shared: the timeline is copied into jobs.
    std::shared_ptr<const TimelineValues> values;
    bool hasValues() const { return values && values->rows() == rows.size(); }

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

// --- The values sidecar ---

struct TimelineMap;

// Where the sidecar of the timeline at `csv_path` is: the file its meta
// "values" names, beside the CSV. Empty when the meta has no "values" (a
// timeline emulated without --values; a stale sidecar beside it is not used).
QString timelineValuesPath(const QString& csv_path, const InstrTimeline& tl);
// Reads a sidecar for `tl`. False with `err` when it isn't one, is of a newer
// version, or doesn't belong to `tl`: another row count, another meta key, or
// (when the timeline's meta gives one) another sha256.
bool loadTimelineValues(const QString& path, const InstrTimeline& tl, TimelineValues& out, QString& err);
// Finds and reads the sidecar of the timeline at `csv_path` into tl.values.
// True if it was attached. `note` says why not when the timeline names one
// that couldn't be used (missing, damaged, out of date), empty otherwise.
bool attachTimelineValues(const QString& csv_path, InstrTimeline& tl, QString& note);
// What row `row` wrote, in plain text, one item per line: "writes r3 =
// 0x000000ff (was 0x0000000f)", "loads [0x20000010] = 0x00000007",
// "HW 8, HD 4". Empty without values. At most `max_items` register writes and
// bus beats each are listed, then "… N more".
QStringList rowValueLines(const InstrTimeline& tl, size_t row, int max_items = 6);
// The predicted leakage curve: for each of the plot's `n` samples (raw sample
// raw_offset + i), the Hamming weight (or with `distance`, the Hamming
// distance) of what the instruction that ran `lag_cycles` before it wrote,
// as scoreRows credits samples to rows. NaN where that row wrote nothing, or
// outside the timeline. Empty without values.
std::vector<float> predictedLeakage(const InstrTimeline& tl, const TimelineMap& map, int64_t n, double raw_offset,
                                    double lag_cycles, bool distance);
// The least-squares line curve ≈ offset + scale · pred over the samples where
// both are finite, and their Pearson correlation r: how well the prediction
// explains the curve, and what to draw it as so it lies on the curve's own
// scale (an HW of 0..32 next to a trace in volts would be off the plot).
// scale 0 and r NaN when fewer than 2 samples or either side is constant.
struct PredictedFit {
    double scale = 0, offset = 0;
    double r = std::numeric_limits<double>::quiet_NaN();
    int64_t samples = 0;
};
PredictedFit fitPredicted(const std::vector<float>& pred, const float* curve, int64_t n);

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
    // Moves cycle 0 and every anchor by `samples` (the whole alignment slides).
    void shift(double samples);
};

// How straight the anchors lie: the least-squares line sample = intercept +
// slope · cycle through them, and each anchor's distance from it (samples).
// slope is the effective R the anchors say the device ran at, intercept the
// cycle 0 they say; the residuals are what the stretching between anchors
// takes up beyond a plain clock error: the emulator's timing being off
// locally (a few cycles per call), or an anchor in the wrong place. With
// fewer than 2 anchors (or all on one cycle) slope is NaN and the residuals
// empty; with 2 they are 0, so they mean something from 3 on. rms in samples.
struct AnchorLine {
    double slope = std::numeric_limits<double>::quiet_NaN();
    double intercept = std::numeric_limits<double>::quiet_NaN();
    double rms = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> residual;   // per anchor, sample − line, in the anchors' order
};
AnchorLine anchorLine(const std::vector<std::pair<double, double>>& anchors);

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
// samples[row] = how many finite samples were credited to the row, and
// samples_per_cycle the mapping's R: together they say how many independent
// looks the max was taken over (see effectiveLooks), which the size-corrected
// score needs. Both may be left empty / 0 (a hand-built RowScores): every row
// then counts as one look.
struct RowScores {
    std::vector<float>   score;
    std::vector<int64_t> peak;
    std::vector<uint32_t> samples;
    double samples_per_cycle = 0;
};
RowScores scoreRows(const InstrTimeline& tl, const TimelineMap& map, const float* curve, int64_t n,
                    double raw_offset, double lag_cycles);

// --- How large a value is by chance ---

// What the plot's main curve is, read from its y-axis label: each kind has its
// own scale (a t-test is in units of its standard error, an SNR or a
// correlation are not), so one fixed threshold can't serve them all.
enum class CurveKind { TTest, Snr, Correlation, Other };
CurveKind curveKindOf(const QString& y_label);
QString curveKindName(CurveKind kind);

// The curve's values where nothing leaks, as a normal distribution: a t-test
// has mean 0 and standard deviation 1 by construction. For the other kinds
// the spread is estimated from the curve itself, which is noise at nearly
// every sample (robustly: from its median and median absolute deviation, so
// the few leaking samples don't move it). A signed curve (a correlation) is
// taken as centred on 0 and tested two-sided on |value|; a curve that is
// never negative (an SNR) is tested one-sided above its median.
// sigma 0 = unknown (an empty or constant curve): no corrected score then.
struct NullModel {
    double centre = 0, sigma = 0;
    bool two_sided = true;
    bool valid() const { return std::isfinite(sigma) && sigma > 0 && std::isfinite(centre); }
};
NullModel nullModelFor(CurveKind kind, const float* curve, int64_t n);
// The value `z` null standard deviations out (the default threshold: 4.5 for
// a t-test, as TVLA uses, and the same distance on the other curves' own scale).
// NaN for an invalid model.
double nullThreshold(const NullModel& m, double z = 4.5);
// How many independent looks a max over `samples` samples is: neighbouring
// samples of one cycle are strongly correlated (the scope oversamples the
// clock), so a cycle counts once. At least 1.
double effectiveLooks(double samples, double samples_per_cycle);
// -log10 of the probability that the max of `looks` independent null values
// reaches `value` (Šidák: 1 - (1 - p)^looks, p that of one value). Long
// instructions and code that runs often get many looks, so the same max
// |value| is less surprising there; this puts them on one scale. 0 for a
// value at or under the centre or an invalid model; large values stay finite.
double correctedLog10P(const NullModel& m, double value, double looks);
// The value the max of `looks` null values stays under with probability
// 1 - p (p = 0.5: the median of that max, "what chance alone reaches").
double nullMax(const NullModel& m, double looks, double p = 0.5);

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
    // Independent looks (effectiveLooks) its scored rows cover, all together
    // and per iteration (parallel to per_iter, 0 where it didn't run).
    double looks = 0;
    std::vector<float> per_iter_looks;
    // With a null model: -log10 of the size-corrected p of best over looks
    // (correctedLog10P); NaN without one.
    float sig = std::numeric_limits<float>::quiet_NaN();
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
// With `null` (size-corrected), agg is in -log10 p instead: of best over all
// the group's looks for RankAgg::Best, else the median or worst over the
// iterations of each iteration's value over that iteration's looks. A
// function covering thousands of cycles then no longer wins on one chance
// spike over a single instruction with a slightly lower peak.
std::vector<RankGroup> rankGroups(const InstrTimeline& tl, const RowScores& s, RankBy by,
                                  const std::vector<int>& iter, int n_iter, float threshold,
                                  RankAgg agg = RankAgg::Best, const NullModel* null = nullptr);

// --- Which lag fits best ---

// One lag tried by scanLag: `consistent` = code locations (grouped by `by`)
// at or over the threshold in every iteration they ran in (at least two),
// `hits` = their iterations over it summed over all groups, `dep_consistent`
// = the consistent ones whose rows depend on a key bit (0 without a dep
// column).
struct LagScore {
    double lag = 0;
    int consistent = 0, hits = 0, dep_consistent = 0;
};
// Scores the curve at each lag lo, lo + step, … hi (cycles) and picks the
// best: with a dep column, the most consistent key-dependent locations
// first; then the most consistent locations, then the most hits, then the
// smallest lag. A leak is a property of the code, so it shows at the same
// instruction in every iteration, and noise over the threshold doesn't
// repeat. In straight-line constant-time code a wrong lag credits the peak
// to the same neighbour in every iteration, which is just as consistent:
// only where instruction lengths differ between iterations does consistency
// alone tell lags apart. The dep column does: the right lag puts the peaks on
// the instructions that depend on the key. best = -1 when nothing repeats
// over the threshold at any lag or there are fewer than two iterations.
// RankBy Execution is scanned as Pc (a run is in one iteration only).
struct LagScan {
    std::vector<LagScore> lags;
    int best = -1;
};
LagScan scanLag(const InstrTimeline& tl, const TimelineMap& map, const float* curve, int64_t n, double raw_offset,
                const std::vector<int>& iter, int n_iter, RankBy by, float threshold, double lo = 0, double hi = 6,
                double step = 0.5);
// The row running the same code as `row` in iteration iter[row] + delta: the
// same pc whatever `by` is when the timeline has addresses (without them,
// the same file:line for SourceLine and the same function for Function, by
// position), and when it runs several times in an iteration, the same
// occurrence (the k-th matches the k-th). -1 if there is none, `row` is in
// no iteration, or Pc/Execution is asked of a timeline without addresses.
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
// What a warning is about, most severe first (the order they are sorted in):
// the replay didn't reproduce the trace; the file is cut short; it was made
// with another setup than the one here (emulating again fixes those two);
// it doesn't fit the plot (the mapping); what it found about the code
// (control flow on a key bit), which no new emulation changes.
enum class WarningKind { Replay, CutShort, Provenance, Mapping, Finding };
struct TimelineWarning {
    QString text;
    WarningKind kind = WarningKind::Provenance;
    // Whether emulating again with the setup here would make it go away.
    bool emulateFixes() const { return kind == WarningKind::CutShort || kind == WarningKind::Provenance; }
};
// checkTimeline with each warning's kind, sorted most severe first (stable:
// the same kind keeps checkTimeline's order). checkTimeline is its texts.
std::vector<TimelineWarning> checkTimelineKinds(const InstrTimeline& tl, const QString& elf_sha256,
                                                const QString& function, const QString& args_line,
                                                const QString& window, const TimelineMap& map,
                                                int64_t trace_samples, double raw_offset,
                                                const QString& target = {});

// --- Finding an instruction ---

// The next row from `from` (exclusive; -1 = before the first) in direction
// `dir` (+1 forward, -1 back), wrapping around, that matches `query`:
// "0x80001a4" (or "80001a4h") an address, "file.c:118" or ":118" a source
// line (the file by its name's end), anything else a case-insensitive part
// of the mnemonic, "mnemonic operands" or the function. -1 if none matches.
int findRow(const InstrTimeline& tl, const QString& query, int from, int dir = 1);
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

// Which emulator wrote the timeline: "native" (the built-in one: meta
// scasim.emulator, or an older native file's scasim.timeline_sha
// "native-<N>"), "Python" (sca-sim-trace: a scasim block without either), or
// empty when the meta doesn't say (no scasim block).
QString timelineEmulator(const QJsonObject& meta);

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
// the mapping so it comes back with it. `lead_cycles` is the timeline lead-in
// (leadInCycles) the origin includes: mappingKey doesn't cover it, so a
// timeline emulated again with a lead-in finds the mapping saved without one,
// and restoring moves the origin by the difference.
QJsonObject mappingToJson(const TimelineMap& map, double clock_mhz, double rate_msps, double latency_cycles = 0,
                          double lead_cycles = 0);
// False with `err` (and `map` unchanged) on missing or bad numbers, or anchors
// that run backwards. `latency_cycles` and `lead_cycles`, if given, get the
// saved latency and lead-in (0 for a mapping saved without one).
bool mappingFromJson(const QJsonObject& o, TimelineMap& map, double& clock_mhz, double& rate_msps, QString& err,
                     double* latency_cycles = nullptr, double* lead_cycles = nullptr);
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
// by every fit and can't be seen in them. Head 0 is put where the last anchor
// before it reaches with the fitted rate (the spacing from head 0 to the last
// accepted head), as if the device ran that much slower or faster from there
// on, and every fit moves with it. With no anchor before it, the first anchor
// after it is reached backwards with that rate; with no anchors at all, cycle 0
// at map.origin is the start. An anchor inside iteration 0 (at head 0 or
// after it, before the first fitted head) keeps head 0 where `map` has it. `*head0` gets its place (sample; predicted = where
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

// --- Measuring the clock ---

// The device's clock as the trace shows it: every cycle switches, so a mean
// trace has a narrow line at the clock frequency. The strongest bin of the
// (Hann-windowed, zero-padded) spectrum within ±tol of `guess_mhz` is taken,
// and placed between bins by a parabola through the log magnitudes of it and
// its neighbours. Only the first max_samples are used (the resolution is
// already far finer than needed).
// The answer is in the units of rate_msps: a wrong sample rate gives a clock
// wrong by the same factor, but R = rate / clock (what the mapping uses)
// comes out right either way, as it only depends on where the line sits
// among the samples.
// mhz NaN, with `why`, when the band is empty or outside the spectrum, the
// trace is too short or flat, or the strongest bin is on the band's edge
// (the line, if any, is outside it: check the guess). prominence_db is the
// peak over the band's median: under about 10 dB the line is not clearly
// there and the value shouldn't be trusted.
struct ClockMeasure {
    double mhz = std::numeric_limits<double>::quiet_NaN();
    double prominence_db = 0;
    double resolution_mhz = 0;   // one FFT bin
    QString why;
};
ClockMeasure measureClock(const float* x, int64_t n, double rate_msps, double guess_mhz, double tol = 0.03,
                          int64_t max_samples = int64_t(1) << 22);

// --- Comparing timelines: another build, another input, another iteration ---

// What one row is matched on. Pc: its address, when both timelines run the
// same build. Code: its function, source line (or operands, without a line)
// and mnemonic, which survive a rebuild that moves the addresses. Neither
// uses the call number: an older emulator numbers calls differently.
enum class DiffKey : uint8_t { Pc, Code };
// Pc when both have addresses and the same build: the same meta elf_sha256,
// or, when either file lacks one, every address both ran holds the same
// instruction in both. Code otherwise.
DiffKey diffKeyFor(const InstrTimeline& a, const InstrTimeline& b);

// One step of the aligned instruction streams: a row of A and its match in
// B (Same, or Timing when it takes another number of cycles), or a row only
// one of them ran (OnlyA: inserted in A; OnlyB: missing from A).
enum class DiffOp : uint8_t { Same = 0, Timing = 1, OnlyA = 2, OnlyB = 3 };
struct DiffPair {
    int a = -1, b = -1;   // rows (absolute); -1 on the side that lacks it
    DiffOp op = DiffOp::Same;
};
// A run of pairs that aren't Same. Rows [a0, a1) of A and [b0, b1) of B; an
// empty side is where the other's rows would go (a0 == a1: before row a0).
struct DiffHunk {
    int a0 = 0, a1 = 0, b0 = 0, b1 = 0;
    int only_a = 0, only_b = 0, timing = 0;
    int64_t cycles_a = 0, cycles_b = 0;   // what its rows take in each
};
struct TimelineDiff {
    DiffKey key = DiffKey::Pc;
    std::vector<DiffPair> pairs;   // both ranges in order
    std::vector<DiffHunk> hunks;
    int same = 0, timing = 0, only_a = 0, only_b = 0;
    int64_t cycles_a = 0, cycles_b = 0;   // the whole ranges
    // A stretch too different to align row by row in reasonable time was
    // taken as replaced (all of it OnlyA, then OnlyB): the counts are an
    // upper bound there.
    bool approximate = false;
    bool identical() const { return timing == 0 && only_a == 0 && only_b == 0; }
    bool sameCode() const { return only_a == 0 && only_b == 0; }
};
// Aligns rows [a0, a1) of `a` with [b0, b1) of `b` (a and b may be one
// timeline): first by function runs, so a changed loop body doesn't throw
// the rest out of step, then row by row inside what differs (Myers' diff,
// fewest rows inserted and removed). Matched rows whose cycle counts differ
// are Timing. Ranges are clamped to the timelines.
TimelineDiff diffTimelineRows(const InstrTimeline& a, int a0, int a1, const InstrTimeline& b, int b0, int b1,
                              DiffKey key);
// The whole of `a` against the whole of `b`, keyed by diffKeyFor.
TimelineDiff diffTimelines(const InstrTimeline& a, const InstrTimeline& b);
// One line for a hunk: "2 instructions not in other.csv, 1 instruction with
// other timing (+3 cycles here)". `other` names the other side ("other.csv",
// "iteration 0").
QString diffHunkText(const DiffHunk& h, const QString& other);
// A verdict on the whole diff, one sentence.
QString diffSummary(const TimelineDiff& d, const QString& other);

// Per row of A, for the strip: op[i] = DiffOp of row i (Same for rows the
// diff didn't cover), other[i] = its match in B (-1 if none), and gaps =
// rows of A before which B has rows A lacks, with how many (a row of
// a.rows.size() = after the last). Adds to marks already sized for A (so
// several diffs over disjoint ranges, one per iteration, can share it).
struct DiffMarks {
    std::vector<uint8_t> op;
    std::vector<int> other;
    std::vector<std::pair<int, int>> gaps;
    void resize(size_t rows) { op.assign(rows, 0); other.assign(rows, -1); gaps.clear(); }
};
void markDiff(const TimelineDiff& d, DiffMarks& marks);

// Constant time across iterations: each iteration's rows compared with a
// reference iteration, one of those that run the most common instruction
// sequence with the most common timing. An iteration that runs other code
// (control) or the same code in another number of cycles (timing) means
// the ladder step isn't constant-time, or the iterations aren't what
// iterationOfRows took them to be. The first iteration may start with the
// trigger's own code and the last be cut short where the window closes
// and run into what follows: one stretch of differences reaching the
// window's own end of either is an edge, listed but not counted.
struct IterationDiff {
    int n_iter = 0;
    int ref = -1;
    struct Item {
        int iter = -1;
        bool edge = false;      // only the window's start or end differs
        TimelineDiff diff;      // its rows (A) against ref's (B)
    };
    std::vector<Item> differing;   // in iteration order, edges included
    int control = 0, timing = 0;   // non-edge iterations that run other code / only other timing
    bool constantTime() const { return control == 0 && timing == 0; }
};
// `iter` as from iterationOfRows. With fewer than two iterations, n_iter
// says how many and nothing is compared.
IterationDiff diffIterations(const InstrTimeline& tl, const std::vector<int>& iter);
// One sentence: "All 255 iterations run the same instructions in the same
// cycles." or which ones differ and how. Empty with fewer than two.
QString iterationDiffSummary(const IterationDiff& d);
