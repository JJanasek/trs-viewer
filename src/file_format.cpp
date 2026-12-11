#include "file_format.h"
#include "trace_window.h"

#include "align.h"

#include <QFileInfo>

#include <algorithm>

FileFormatRegistry& FileFormatRegistry::instance() {
    static FileFormatRegistry reg = [] {
        FileFormatRegistry r;
        addBuiltinTraceFormats(r);
        return r;
    }();
    return reg;
}

bool FileFormatRegistry::add(FileFormatInfo info) {
    const char* problem = !info.open && !info.create ? "neither open() nor create()"
                        : info.extensions.isEmpty() ? "no extension" : nullptr;
    for (QString& e : info.extensions) {
        e = e.toLower();
        if (e.startsWith('.')) e.remove(0, 1);
        if (e.isEmpty()) problem = "an empty extension";
        for (const auto& other : infos_)
            if (other.extensions.contains(e)) problem = "an extension already taken";
    }
    if (info.name.isEmpty()) info.name = info.id;
    return accept(std::move(info), "file format", problem);
}

const FileFormatInfo* FileFormatRegistry::forPath(const QString& path) const {
    const QString ext = QFileInfo(path).suffix().toLower();
    if (ext.isEmpty()) return nullptr;
    for (const auto& i : infos_)
        if (i.extensions.contains(ext)) return &i;
    return nullptr;
}

QStringList FileFormatRegistry::openPatterns() const {
    QStringList out;
    for (const auto& i : infos_)
        if (i.open)
            for (const QString& e : i.extensions) out << "*." + e;
    return out;
}

bool exportTracesWith(const FileFormatInfo& format, const QString& path, TrsFile* src,
                      const TraceExportRange& range,
                      const std::vector<std::shared_ptr<ITransform>>& pipeline,
                      const std::function<bool(int32_t, int32_t)>& progress,
                      QString& err, int32_t* n_written, QString* note)
{
    if (!format.create) { err = QString("%1 cannot be written.").arg(format.name); return false; }
    const TrsHeader& h = src->header();
    const int32_t n_req = std::min(range.count, h.num_traces - range.first_trace);
    if (n_req <= 0) { err = "No traces to export."; return false; }
    const int64_t first_sample = range.first_sample;
    const int64_t window = rawWindowLength(h.num_samples, first_sample, range.num_samples);
    if (window <= 0) { err = "No samples to export."; return false; }
    int64_t read_lo = range.read_lo, read_hi = range.read_hi;
    if (read_hi <= read_lo) { read_lo = first_sample; read_hi = first_sample + window; }

    // The traces the alignment keeps.
    const std::vector<int32_t> keep = keptTraces(range.shifts, range.shifts_first_trace,
                                                 range.first_trace, n_req);
    if (keep.empty()) {
        err = "No traces to export (all discarded by alignment, or outside its range).";
        return false;
    }

    const int64_t out_samples = processedCountForRaw(pipeline, window);

    if (out_samples <= 0) {
        err = "No samples are left after the pipeline: widen the sample range or change the pipeline.";
        return false;
    }

    TraceSetShape shape;
    shape.num_traces  = static_cast<int32_t>(keep.size());
    shape.num_samples = out_samples;
    shape.data_length = h.data_length;
    shape.source      = &h;
    shape.keeps_sample_positions = keepsSamplePositions(pipeline);
    shape.processed   = !pipeline.empty();
    shape.float_samples = range.float_samples;
    std::unique_ptr<TraceWriter> writer = format.create(path, shape, err);
    if (!writer) {
        if (err.isEmpty()) err = "Cannot write " + path;
        return false;
    }

    // Read and run through the pipeline on several threads, written in order.
    // Room for the raw read and for what the pipeline makes of it: a stage
    // can produce more samples than it was given.
    const int threads = workerThreads();
    auto pipelines = pipelinePerThread(pipeline, threads);
    bool cancelled = false, failed = false;
    std::vector<uint8_t> data;
    readInParallel(shape.num_traces, peakCountForRaw(pipeline, window), threads,
        [&](int tid, int32_t k, float* buf) -> int64_t {
            const int32_t trace = keep[static_cast<size_t>(k)];
            // The window, moved by the trace's shift; zero where that leaves
            // the samples it may read.
            const int64_t start = first_sample + *shiftOf(range.shifts, range.shifts_first_trace, trace);
            if (!readShiftedWindow(src, trace, start, window, read_lo, read_hi, buf)) return -1;
            const int64_t n = applyPipeline(pipelines[static_cast<size_t>(tid)], buf, window);
            if (n < out_samples) std::fill(buf + std::max<int64_t>(n, 0), buf + out_samples, 0.0f);
            return 0;
        },
        [&](int32_t k, int64_t status, const float* buf) {
            const int32_t trace = keep[static_cast<size_t>(k)];
            if (status < 0) {
                err = QString("Cannot read trace %1.").arg(trace);
                return !(failed = true);
            }
            data.clear();
            if (shape.data_length > 0) {
                data = src->readData(trace);
                data.resize(static_cast<size_t>(shape.data_length), 0);   // writers take exactly this many
            }
            if (!writer->write(buf, data.empty() ? nullptr : data.data(), err)) {
                if (err.isEmpty()) err = "Writing " + path + " failed.";
                return !(failed = true);
            }
            return true;
        },
        [&](int32_t done, int32_t total) {
            if (done < total && progress && !progress(done, total)) return !(cancelled = true);
            return true;
        });
    if (failed) return false;
    if (cancelled) { err = kExportCancelled; return false; }
    if (progress && !progress(shape.num_traces, shape.num_traces)) { err = kExportCancelled; return false; }
    if (!writer->finish(err)) {
        if (err.isEmpty()) err = "Writing " + path + " failed.";
        return false;
    }
    if (n_written) *n_written = shape.num_traces;
    if (note) *note = writer->note();
    return true;
}
