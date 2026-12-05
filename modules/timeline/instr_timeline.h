#pragma once
// An instruction timeline: what the firmware ran at each clock cycle, one row
// per executed instruction, as written by sca-sim-trace
// (python -m scasim.timeline fw.elf FUNCTION --out x.timeline.csv).
// TimelineMap places cycles on the trace's sample axis.

#include <QJsonObject>
#include <QString>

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
    QString function;      // "crypto_scalarmult_curve25519"
    QString args;          // --buf … --set g_sca_trig_region=…
    QString window;        // "gate" when it only records some iterations
    QString platform;      // meta.json "platform", e.g. "CW308_SAM4S"
    QString hex;           // the firmware .hex found beside the capture, if any
    QString hex_note;      // why no .hex was taken (missing, or several to choose from)
    double  origin = std::numeric_limits<double>::quiet_NaN();     // presamples
    double  rate_msps = std::numeric_limits<double>::quiet_NaN();
    QString summary;       // one line for the status label
};
// `dir` is the capture folder (or a file in it). False with `err` if it has
// no meta.json this understands.
bool readCaptureSetup(const QString& dir, CaptureSetup& out, QString& err);

// Whether the ELF's loaded segments hold exactly the bytes of the Intel HEX
// image (the same build, whatever the file names say).
bool elfMatchesHex(const QString& elf, const QString& hex);
