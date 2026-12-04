// The built-in export formats (TRS, NPY, NPZ) as TraceWriters, so every
// export goes through exportTracesWith() (file_format.h): the same range,
// alignment, pipeline and cancel handling whatever the format.

#include "file_format.h"
#include "npz.h"

#include <QFileInfo>
#include <QSaveFile>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <type_traits>

namespace {

void putLe(std::vector<uint8_t>& v, uint64_t x, int bytes) {
    for (int i = 0; i < bytes; i++) v.push_back(static_cast<uint8_t>(x >> (8 * i)));
}

// A TLV of any length (127 and over take the long form: 0x84 and 4 length bytes).
void putTlv(std::vector<uint8_t>& v, uint8_t tag, const void* data, size_t len) {
    v.push_back(tag);
    if (len < 0x80) {
        v.push_back(static_cast<uint8_t>(len));
    } else {
        v.push_back(0x84);
        putLe(v, len, 4);
    }
    const auto* d = static_cast<const uint8_t*>(data);
    v.insert(v.end(), d, d + len);
}

void putStr(std::vector<uint8_t>& v, uint8_t tag, const std::string& s) {
    if (!s.empty()) putTlv(v, tag, s.data(), s.size());
}

void putF32(std::vector<uint8_t>& v, uint8_t tag, float f) { putTlv(v, tag, &f, 4); }

int sampleBytes(SampleType t) {
    switch (t) {
    case SampleType::INT8:  return 1;
    case SampleType::INT16: return 2;
    case SampleType::INT32: return 4;
    default:                return 4;
    }
}

// Rounds to the nearest integer of T, clamping (and counting) what doesn't fit.
template <class T>
void toInt(const float* in, int64_t n, uint8_t* out, int64_t& clipped) {
    for (int64_t i = 0; i < n; i++) {
        const double r = std::round(static_cast<double>(in[i]));
        // NaN has no integer: written as 0 and counted with the clipped.
        const double c = std::isnan(r) ? 0.0
            : std::clamp<double>(r, std::numeric_limits<T>::min(), std::numeric_limits<T>::max());
        if (c != r) clipped++;
        const T v = static_cast<T>(c);
        std::memcpy(out + i * static_cast<int64_t>(sizeof(T)), &v, sizeof(T));
    }
}

class TrsTraceWriter : public TraceWriter {
public:
    TrsTraceWriter(const QString& path, const TraceSetShape& shape)
        : file_(path), shape_(shape), type_(shape.source ? shape.source->sample_type : SampleType::FLOAT32) {}

    bool start(QString& err) {
        if (!file_.open(QIODevice::WriteOnly)) { err = "Cannot create " + file_.fileName(); return false; }
        static const TrsHeader kNone{};
        const auto hdr = buildTrsHeader(shape_.source ? *shape_.source : kNone, shape_.num_traces,
                                        shape_.num_samples, shape_.data_length,
                                        shape_.keeps_sample_positions, !shape_.processed);
        return put(hdr.data(), hdr.size(), err);
    }

    bool write(const float* samples, const uint8_t* data, QString& err) override {
        if (shape_.data_length > 0) {
            zeros_.assign(static_cast<size_t>(shape_.data_length), 0);
            if (!put(data ? data : zeros_.data(), static_cast<size_t>(shape_.data_length), err)) return false;
        }
        const int64_t n = shape_.num_samples;
        conv_.resize(static_cast<size_t>(n * sampleBytes(type_)));
        switch (type_) {
        case SampleType::INT8:  toInt<int8_t>(samples, n, conv_.data(), clipped_); break;
        case SampleType::INT16: toInt<int16_t>(samples, n, conv_.data(), clipped_); break;
        case SampleType::INT32: toInt<int32_t>(samples, n, conv_.data(), clipped_); break;
        default: std::memcpy(conv_.data(), samples, conv_.size()); break;
        }
        return put(conv_.data(), conv_.size(), err);
    }

    bool finish(QString& err) override {
        if (!file_.commit()) { err = "Writing " + file_.fileName() + " failed."; return false; }
        return true;
    }

    QString note() const override {
        if (clipped_ == 0) return {};
        return QString("%1 sample value(s) were clamped to fit the original %2-bit format.")
            .arg(clipped_).arg(sampleBytes(type_) * 8);
    }

private:
    bool put(const void* p, size_t n, QString& err) {
        if (file_.write(static_cast<const char*>(p), static_cast<qint64>(n)) != static_cast<qint64>(n)) {
            err = "Writing " + file_.fileName() + " failed: " + file_.errorString();
            return false;
        }
        return true;
    }

    QSaveFile file_;
    TraceSetShape shape_;
    SampleType type_;
    std::vector<uint8_t> conv_, zeros_;
    int64_t clipped_ = 0;
};

// float32 matrix, one row per trace, streamed: the shape is known up front.
class NpyTraceWriter : public TraceWriter {
public:
    NpyTraceWriter(const QString& path, const TraceSetShape& shape) : file_(path), shape_(shape) {}

    bool start(QString& err) {
        const auto hdr = buildNpyHeader("<f4", {shape_.num_traces, shape_.num_samples});
        if (!file_.open(QIODevice::WriteOnly)) { err = "Cannot create " + file_.fileName(); return false; }
        return put(hdr.data(), hdr.size(), err);
    }

    bool write(const float* samples, const uint8_t*, QString& err) override {
        return put(samples, static_cast<size_t>(shape_.num_samples) * sizeof(float), err);
    }

    bool finish(QString& err) override {
        if (!file_.commit()) { err = "Writing " + file_.fileName() + " failed."; return false; }
        return true;
    }

private:
    bool put(const void* p, size_t n, QString& err) {
        if (file_.write(static_cast<const char*>(p), static_cast<qint64>(n)) != static_cast<qint64>(n)) {
            err = "Writing " + file_.fileName() + " failed: " + file_.errorString();
            return false;
        }
        return true;
    }

    QSaveFile file_;
    TraceSetShape shape_;
};

// traces.npy, and data.npy when there are data bytes. The archive is written
// at the end, so the traces are held in memory until then.
class NpzTraceWriter : public TraceWriter {
public:
    NpzTraceWriter(const QString& path, const TraceSetShape& shape) : zip_(path), shape_(shape) {}

    // traces.npy is streamed to the file as the traces come; data.npy (the
    // data bytes, small) is kept and written after it.
    bool start(QString& err) {
        const auto header = buildNpyHeader("<f4", {shape_.num_traces, shape_.num_samples});
        const uint64_t traces = header.size() + static_cast<uint64_t>(shape_.num_traces)
                              * static_cast<uint64_t>(shape_.num_samples) * sizeof(float);
        const int64_t dl = std::max<int16_t>(0, shape_.data_length);
        std::vector<std::pair<std::string, uint64_t>> sizes{{"traces.npy", traces}};
        if (dl > 0) {
            sizes.push_back({"data.npy", buildNpyHeader("|u1", {shape_.num_traces, dl}).size()
                                         + static_cast<uint64_t>(shape_.num_traces) * dl});
            data_.reserve(static_cast<size_t>(shape_.num_traces) * static_cast<size_t>(dl));
        }
        return NpzStream::fits(sizes, err) && zip_.open(err) && zip_.beginEntry("traces.npy", traces, err)
            && zip_.append(header.data(), header.size(), err);
    }

    bool write(const float* samples, const uint8_t* data, QString& err) override {
        if (shape_.data_length > 0) {
            if (data) data_.insert(data_.end(), data, data + shape_.data_length);
            else      data_.resize(data_.size() + static_cast<size_t>(shape_.data_length), 0);
        }
        return zip_.append(samples, static_cast<size_t>(shape_.num_samples) * sizeof(float), err);
    }

    bool finish(QString& err) override {
        if (!zip_.endEntry(err)) return false;
        if (shape_.data_length > 0) {
            const auto bytes = buildNpy("|u1", {shape_.num_traces, shape_.data_length}, data_.data(), data_.size());
            if (!zip_.beginEntry("data.npy", bytes.size(), err) || !zip_.append(bytes.data(), bytes.size(), err)
                || !zip_.endEntry(err))
                return false;
        }
        return zip_.commit(err);
    }

private:
    NpzStream zip_;
    TraceSetShape shape_;
    std::vector<uint8_t> data_;
};

template <class W>
std::unique_ptr<TraceWriter> startWriter(const QString& path, const TraceSetShape& shape, QString& err) {
    auto w = std::make_unique<W>(path, shape);
    if (!w->start(err)) return nullptr;
    return w;
}

}  // namespace

std::vector<uint8_t> buildTrsHeader(const TrsHeader& h, int32_t n_traces, int64_t n_samples,
                                    int16_t data_length, bool keep_x_axis, bool keep_y_axis) {
    // SAMPLE_CODING: lower nibble = bytes per sample, bit 4 = float.
    uint8_t coding = 0x14;
    switch (h.sample_type) {
    case SampleType::INT8:    coding = 0x01; break;
    case SampleType::INT16:   coding = 0x02; break;
    case SampleType::INT32:   coding = 0x04; break;
    case SampleType::FLOAT32: coding = 0x14; break;
    }
    std::vector<uint8_t> v, b;
    b.clear(); putLe(b, static_cast<uint32_t>(n_traces), 4);  putTlv(v, 0x41, b.data(), 4);   // NUMBER_TRACES
    b.clear(); putLe(b, static_cast<uint32_t>(n_samples), 4); putTlv(v, 0x42, b.data(), 4);   // NUMBER_SAMPLES
    putTlv(v, 0x43, &coding, 1);                                                             // SAMPLE_CODING
    if (data_length > 0) { b.clear(); putLe(b, static_cast<uint16_t>(data_length), 2); putTlv(v, 0x44, b.data(), 2); }
    // What the source says about itself. The data bytes are copied as they
    // are, so the per-trace field definitions still fit them; the time axis
    // only if the pipeline keeps sample positions, the value axis only if
    // there is no pipeline at all.
    if (!h.raw_param_defs.empty() || !h.raw_set_params.empty()) {
        const uint8_t v2 = 2;
        putTlv(v, 0x4F, &v2, 1);                                                             // TRS_VERSION
    }
    putStr(v, 0x47, h.description);                                                          // DESCRIPTION
    if (keep_x_axis) {
        putStr(v, 0x49, h.label_x);                                                          // LABEL_X
        if (h.scale_x != 1.0f) putF32(v, 0x4B, h.scale_x);                                   // SCALE_X
    }
    if (keep_y_axis) {
        putStr(v, 0x4A, h.label_y);                                                          // LABEL_Y
        if (h.scale_y != 1.0f) putF32(v, 0x4C, h.scale_y);                                   // SCALE_Y
    }
    if (!h.raw_set_params.empty())                                                           // TRACE_SET_PARAMETERS
        putTlv(v, 0x76, h.raw_set_params.data(), h.raw_set_params.size());
    if (!h.raw_param_defs.empty() && data_length > 0)                                        // TRACE_PARAMETER_DEFINITIONS
        putTlv(v, 0x77, h.raw_param_defs.data(), h.raw_param_defs.size());
    v.push_back(0x5F); v.push_back(0x00);                                                    // TRACE_BLOCK
    return v;
}

void addBuiltinTraceFormats(FileFormatRegistry& reg) {
    FileFormatInfo trs;
    trs.id = "trs";  trs.name = "TRS";  trs.extensions = {"trs"};
    trs.open = [](TrsFile& f, const std::string& path, std::string& err) { return f.open(path, err); };
    trs.create = startWriter<TrsTraceWriter>;
    reg.add(std::move(trs));

    FileFormatInfo list;
    list.id = "trslist";  list.name = "Trace list";  list.extensions = {"trslist"};
    list.open = [](TrsFile& f, const std::string& path, std::string& err) {
        std::vector<std::string> parts;
        return readTraceList(path, parts, err) && f.openCombined(parts, err, path, &openTraceFile);
    };
    list.open_memory = [](const QString& path) {
        std::vector<std::string> parts;
        std::string err;
        int64_t bytes = 0;
        if (readTraceList(path.toStdString(), parts, err))
            for (const std::string& p : parts)
                if (const FileFormatInfo* fmt = FileFormatRegistry::instance().forPath(QString::fromStdString(p));
                    fmt && fmt->open_memory)
                    bytes += fmt->open_memory(QString::fromStdString(p));
        return bytes;
    };
    reg.add(std::move(list));

    FileFormatInfo npy;
    npy.id = "npy";  npy.name = "NPY";  npy.extensions = {"npy"};
    npy.open = [](TrsFile& f, const std::string& path, std::string& err) {
        // Memory-mapped; labels.npz / data.npy next to it give the labels.
        if (!f.openNpy(path, err)) return false;
        QString note, problem;
        attachLabelsNextTo(f, QString::fromStdString(path), note, problem);
        // What was found shows as the tab's labels; only a refusal is a note.
        if (!problem.isEmpty()) f.addNote((problem + " The traces open without labels.").toStdString());
        return true;
    };
    npy.open_memory = [](const QString& path) -> int64_t {
        // The labels are read whole: about three times their file.
        const QString labels = findLabelsNextTo(path);
        return labels.isEmpty() ? 0 : 3 * QFileInfo(labels).size();
    };
    npy.create = startWriter<NpyTraceWriter>;
    reg.add(std::move(npy));

    FileFormatInfo npz;
    npz.id = "npz";  npz.name = "NPZ";  npz.extensions = {"npz"};
    npz.open = openNpzTraces;
    // Read whole: the archive's entries, the traces taken from them and the
    // trace set made of those, about three times the file (more compressed).
    npz.open_memory = [](const QString& path) { return 3 * QFileInfo(path).size(); };
    npz.create = startWriter<NpzTraceWriter>;
    reg.add(std::move(npz));
}

bool saveTrsMatrix(const QString& path, const float* data, int32_t n_traces, int64_t n_samples,
                   QString& err) {
    const auto hdr = buildTrsHeader(TrsHeader{}, n_traces, n_samples, 0, false, false);
    const qint64 body = static_cast<qint64>(n_traces) * n_samples * static_cast<qint64>(sizeof(float));
    QSaveFile f(path);
    if (!f.open(QIODevice::WriteOnly)
        || f.write(reinterpret_cast<const char*>(hdr.data()), static_cast<qint64>(hdr.size()))
               != static_cast<qint64>(hdr.size())
        || f.write(reinterpret_cast<const char*>(data), body) != body || !f.commit()) {
        err = "Writing " + path + " failed: " + f.errorString();
        return false;
    }
    return true;
}
