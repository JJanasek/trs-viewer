#pragma once

// ---------------------------------------------------------------------------
// File format registry: every trace file format, by a stable id. The
// built-in ones (trs, trslist, npy, npz) are registered first, the
// modules' after them.
//
// A format registers itself with a file-level
//
//     static const RegisterFileFormat reg({ ... });
//
// in a module (docs/modules.md); modules/csv/ is the example. A format can
// read (open), write (create), or both. Nothing here needs the GUI, so a
// format also works in trs-cli and in tests.
//
// What the entry gets the format:
//  - open: File › Open, drag and drop, Recent files and "Open Several Files as
//    One" accept its extensions (through openTraceFile(), npz.h);
//  - create: an entry in File › Export that writes the active tab's traces as
//    the other exports do: the chosen range, through the pipeline, aligned.
// ---------------------------------------------------------------------------

#include "registry.h"
#include "processing.h"
#include "trs_file.h"

#include <QString>
#include <QStringList>

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

// What an export is about to write.
struct TraceSetShape {
    int32_t num_traces  = 0;    // traces that will be written
    int64_t num_samples = 0;    // samples per trace, after the pipeline
    int16_t data_length = 0;    // data bytes per trace (0: none)
    const TrsHeader* source = nullptr;   // the file the traces come from: scale, names of the data fields
    bool keeps_sample_positions = true;  // sample i is still raw sample first + i (time axis holds)
    bool processed = false;              // a pipeline changed the values (value axis no longer holds)
    bool float_samples = false;          // float32 samples whatever the source's coding (TRS)
};

// Receives an export's traces one at a time, in order.
class TraceWriter {
public:
    virtual ~TraceWriter() = default;
    // One trace: samples[shape.num_samples], data[shape.data_length] (nullptr
    // when there is none). False with err set stops the export.
    virtual bool write(const float* samples, const uint8_t* data, QString& err) = 0;
    // After the last trace: flush and close. Not called after a failure or a
    // cancelled export; the destructor then leaves or removes what was written.
    virtual bool finish(QString& err) = 0;
    // After a successful finish(): something the user should know that isn't
    // a failure (values clamped to the file's sample coding, say).
    virtual QString note() const { return {}; }
};

struct FileFormatInfo {
    // Stable identifier, lower_snake_case.
    QString id;
    // For menus and file dialogs: "CSV (one trace per row)".
    QString name;
    // Without the dot, lower case: {"csv"}. A file is this format's by its
    // extension; the built-in ones (trs, trslist, npy, npz) cannot be taken.
    QStringList extensions;

    // Reads `path` into `f`. A format that fits in memory parses the file and
    // calls f.openFromArray(); attachData()/setParamMap() name its data bytes.
    // False with err set on failure. Leave empty for a write-only format.
    std::function<bool(TrsFile& f, const std::string& path, std::string& err)> open;

    // Starts writing `path`. nullptr with err set on failure. Leave empty for
    // a read-only format.
    std::function<std::unique_ptr<TraceWriter>(const QString& path, const TraceSetShape& shape,
                                               QString& err)> create;

    // Bytes that opening `path` holds in memory (a format read whole, the
    // labels read with it), for a warning before a large one opens. Unset:
    // the file is mapped, nothing to warn about.
    std::function<int64_t(const QString& path)> open_memory;
};

class FileFormatRegistry : public Registry<FileFormatInfo> {
public:
    static FileFormatRegistry& instance();

    // False (and nothing added) if the id is empty or taken, an extension is
    // taken (the built-in ones are), or the format can neither read nor write.
    bool add(FileFormatInfo info);

    // By the extension of `path`; nullptr if no registered format has it.
    const FileFormatInfo* forPath(const QString& path) const;

    // "*.csv *.h5": the extensions of the formats that can be opened.
    QStringList openPatterns() const;

private:
    FileFormatRegistry() = default;
};

using RegisterFileFormat = Registrar<FileFormatRegistry>;

// What to export, as the built-in exports take it.
struct TraceExportRange {
    int32_t first_trace = 0, count = 0;
    // Alignment: shifts[i] belongs to trace shifts_first_trace + i. Empty: none.
    // Otherwise a trace outside the shifts, or marked discarded, is left out.
    std::vector<int32_t> shifts;
    int32_t shifts_first_trace = 0;
    // Raw samples written per trace, before the pipeline (count 0: all).
    int64_t first_sample = 0, num_samples = 0;
    // Raw samples a shifted read may take from ([lo, hi); hi <= lo: only the
    // window above, so a tile doesn't read its neighbour).
    int64_t read_lo = 0, read_hi = 0;
    // Write float32 samples even when the source codes them as integers (a
    // pipeline whose values don't fit them, such as spectra). TRS only: the
    // other formats write float32 anyway.
    bool float_samples = false;
};

// The built-in formats, added to `reg` by FileFormatRegistry::instance():
// "trs" (writes the source file's sample coding and header fields),
// "trslist" (a list of trace files opened as one; read only), "npy" (a
// float32 matrix, one row per trace, with labels found next to it) and "npz"
// (traces.npy, and data.npy with the data bytes).
void addBuiltinTraceFormats(FileFormatRegistry& reg);

// A TRS header for n_traces traces of n_samples samples in `source`'s sample
// coding, with its description, data field definitions and set parameters;
// its time axis (label, scale) only when keep_x_axis, its value axis only
// when keep_y_axis. Ends with the TRACE_BLOCK tag.
std::vector<uint8_t> buildTrsHeader(const TrsHeader& source, int32_t n_traces, int64_t n_samples,
                                    int16_t data_length, bool keep_x_axis, bool keep_y_axis);

// A float32 matrix as a TRS file: n_traces traces of n_samples samples, no
// data bytes. Written atomically (an existing file is kept on failure).
bool saveTrsMatrix(const QString& path, const float* data, int32_t n_traces, int64_t n_samples,
                   QString& err);

// The error an export gives when the user cancelled it (not a failure to report).
inline const QString kExportCancelled = QStringLiteral("Export cancelled.");

// Writes the traces of `src` in `range`, through `pipeline` (each trace from a
// reset pipeline), with `format`. progress(done, total) → false cancels.
// False with err set on failure (kExportCancelled when cancelled); a
// cancelled or failed export leaves no file behind for the built-in formats.
// n_written: traces written (fewer than range.count when the alignment leaves
// some out). note: the writer's note() after success (empty: nothing to say).
bool exportTracesWith(const FileFormatInfo& format, const QString& path, TrsFile* src,
                      const TraceExportRange& range,
                      const std::vector<std::shared_ptr<ITransform>>& pipeline,
                      const std::function<bool(int32_t done, int32_t total)>& progress,
                      QString& err, int32_t* n_written = nullptr, QString* note = nullptr);
