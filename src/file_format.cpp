#include "file_format.h"

#include "align.h"

#include <QFileInfo>

#include <algorithm>

namespace {
const QStringList kBuiltInExtensions = {"trs", "trslist", "npy", "npz"};
}

FileFormatRegistry& FileFormatRegistry::instance() {
    static FileFormatRegistry reg;
    return reg;
}

bool FileFormatRegistry::add(FileFormatInfo info) {
    if (info.id.isEmpty() || find(info.id) || (!info.open && !info.create)) return false;
    for (QString& e : info.extensions) {
        e = e.toLower();
        if (e.startsWith('.')) e.remove(0, 1);
        if (e.isEmpty() || kBuiltInExtensions.contains(e)) return false;
        for (const auto& other : infos_)
            if (other.extensions.contains(e)) return false;
    }
    if (info.extensions.isEmpty()) return false;
    if (info.name.isEmpty()) info.name = info.id;
    infos_.push_back(std::move(info));
    return true;
}

const FileFormatInfo* FileFormatRegistry::find(const QString& id) const {
    for (const auto& i : infos_)
        if (i.id == id) return &i;
    return nullptr;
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

RegisterFileFormat::RegisterFileFormat(FileFormatInfo info) {
    FileFormatRegistry::instance().add(std::move(info));
}

bool exportTracesWith(const FileFormatInfo& format, const QString& path, TrsFile* src,
                      const TraceExportRange& range,
                      const std::vector<std::shared_ptr<ITransform>>& pipeline,
                      const std::function<bool(int32_t, int32_t)>& progress,
                      QString& err, int32_t* n_written)
{
    if (!format.create) { err = QString("%1 cannot be written.").arg(format.name); return false; }
    const TrsHeader& h = src->header();
    const int32_t n_req = std::min(range.count, h.num_traces - range.first_trace);
    if (n_req <= 0) { err = "No traces to export."; return false; }
    const int64_t first_sample = range.first_sample;
    const int64_t window = range.num_samples > 0 ? range.num_samples : h.num_samples - first_sample;
    if (window <= 0) { err = "No samples to export."; return false; }
    int64_t read_lo = range.read_lo, read_hi = range.read_hi;
    if (read_hi <= read_lo) { read_lo = first_sample; read_hi = first_sample + window; }

    // The traces the alignment keeps, with their shifts.
    std::vector<std::pair<int32_t, int32_t>> keep;   // (trace, shift)
    keep.reserve(static_cast<size_t>(n_req));
    for (int32_t i = 0; i < n_req; i++) {
        const int32_t trace = range.first_trace + i;
        int32_t shift = 0;
        if (!range.shifts.empty()) {
            const int64_t si = static_cast<int64_t>(trace) - range.shifts_first_trace;
            if (si < 0 || si >= static_cast<int64_t>(range.shifts.size())) continue;
            shift = range.shifts[static_cast<size_t>(si)];
            if (shift == kAlignDiscardShift) continue;
        }
        keep.push_back({trace, shift});
    }
    if (keep.empty()) {
        err = "No traces to export (all discarded by alignment, or outside its range).";
        return false;
    }

    int64_t out_samples = window;
    for (const auto& t : pipeline) out_samples = t->transformedCount(out_samples);

    if (out_samples <= 0) {
        err = "No samples are left after the pipeline: widen the sample range or change the pipeline.";
        return false;
    }

    TraceSetShape shape;
    shape.num_traces  = static_cast<int32_t>(keep.size());
    shape.num_samples = out_samples;
    shape.data_length = h.data_length;
    shape.source      = &h;
    std::unique_ptr<TraceWriter> writer = format.create(path, shape, err);
    if (!writer) {
        if (err.isEmpty()) err = "Cannot write " + path;
        return false;
    }

    // Room for the raw read and for what the pipeline makes of it: a stage
    // can produce more samples than it was given.
    std::vector<float> buf(static_cast<size_t>(peakCountForRaw(pipeline, window)));
    for (int32_t k = 0; k < shape.num_traces; k++) {
        if (progress && !progress(k, shape.num_traces)) { err = "Export cancelled."; return false; }
        const auto [trace, shift] = keep[static_cast<size_t>(k)];
        // The window, moved by the trace's shift; zero where that leaves the
        // samples it may read.
        std::fill(buf.begin(), buf.end(), 0.0f);
        const int64_t start = first_sample + shift;
        const int64_t lo = std::max(read_lo, start), hi = std::min(read_hi, start + window);
        if (lo < hi) src->readSamples(trace, lo, hi - lo, buf.data() + (lo - start));
        for (const auto& t : pipeline) t->reset();
        int64_t n = window;
        for (const auto& t : pipeline) n = t->apply(buf.data(), n, 0);
        if (n < out_samples) std::fill(buf.begin() + n, buf.begin() + out_samples, 0.0f);

        std::vector<uint8_t> data;
        if (shape.data_length > 0) data = src->readData(trace);
        if (!writer->write(buf.data(), data.empty() ? nullptr : data.data(), err)) {
            if (err.isEmpty()) err = "Writing " + path + " failed.";
            return false;
        }
    }
    if (progress && !progress(shape.num_traces, shape.num_traces)) { err = "Export cancelled."; return false; }
    if (!writer->finish(err)) {
        if (err.isEmpty()) err = "Writing " + path + " failed.";
        return false;
    }
    if (n_written) *n_written = shape.num_traces;
    return true;
}
