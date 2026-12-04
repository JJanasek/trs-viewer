// CSV traces: one trace per row, the samples as numbers separated by commas
// (reading also takes semicolons, tabs and spaces). No data bytes.
//
// This is also the example of a file format module (docs/modules.md): one
// file with a reader, a writer and a registry entry. Nothing else in the tree
// names it. The entry makes File › Open, drag and drop and "Open Several Files
// as One" accept .csv, and adds "CSV" to File › Export.
//
// A CSV is read whole into memory, so it is for small trace sets: reading
// stops with an error before the samples outgrow the memory that is free.

#include "file_format.h"

#include <QFile>
#include <QSaveFile>
#include <QTextStream>

#include <algorithm>
#include <limits>
#include <new>
#include <vector>

namespace {

// Memory free right now (MemAvailable), 0 if unknown. TRS_MEMORY_AVAILABLE_MB
// overrides it, as for the viewer's own memory checks (tests).
int64_t memoryFree() {
    if (const int mb = qEnvironmentVariableIntValue("TRS_MEMORY_AVAILABLE_MB"); mb > 0)
        return static_cast<int64_t>(mb) << 20;
    QFile f("/proc/meminfo");
    if (!f.open(QIODevice::ReadOnly | QIODevice::Text)) return 0;
    while (!f.atEnd()) {
        const QByteArray line = f.readLine();
        if (line.startsWith("MemAvailable:"))
            return line.mid(13).trimmed().split(' ').value(0).toLongLong() * 1024;
    }
    return 0;
}

// Makes room in `samples` for `more` values. The first time, for the whole
// file as its first row predicts it (rows_left more rows like this one), so
// the vector is not grown by doubling; later only if that fell short. False
// if the room needed is more than the memory that is free.
bool reserveSamples(std::vector<float>& samples, int64_t more, int64_t rows_left) {
    const size_t need = samples.size() + static_cast<size_t>(more);
    if (need <= samples.capacity()) return true;
    const size_t want = samples.capacity() == 0
        ? need + static_cast<size_t>(more) * static_cast<size_t>(std::max<int64_t>(rows_left, 0))
        : std::max(need, samples.capacity() + samples.capacity() / 2);
    // Growing keeps the old block until the values are moved over.
    const int64_t extra = static_cast<int64_t>(want * sizeof(float));
    if (const int64_t free_now = memoryFree(); free_now > 0 && extra > free_now) return false;
    samples.reserve(want);
    return true;
}

bool parseCsv(QFile& in, const std::string& path, std::vector<float>& samples,
              int32_t& n_traces, int64_t& n_samples, std::string& err);

bool openCsv(TrsFile& f, const std::string& path, std::string& err) {
    QFile in(QString::fromStdString(path));
    if (!in.open(QIODevice::ReadOnly | QIODevice::Text)) {
        err = "Cannot read " + path;
        return false;
    }
    std::vector<float> samples;
    int32_t n_traces = 0;
    int64_t n_samples = -1;
    try {
        if (!parseCsv(in, path, samples, n_traces, n_samples, err)) return false;
    } catch (const std::bad_alloc&) {
        err = path + ": not enough memory to read this CSV";
        return false;
    }
    return f.openFromArray(std::move(samples), n_traces, static_cast<int32_t>(n_samples), path);
}

bool parseCsv(QFile& in, const std::string& path, std::vector<float>& samples,
              int32_t& n_traces, int64_t& n_samples, std::string& err) {
    int line_no = 0;
    std::vector<float> row;   // the values of one line
    bool seen_row = false;
    while (!in.atEnd()) {
        const QByteArray line = in.readLine().trimmed();
        line_no++;
        if (line.isEmpty() || line.startsWith('#')) continue;
        const bool first_row = !seen_row;   // only the first row may be a header
        seen_row = true;
        // Commas and semicolons separate fields, so an empty field between
        // them is an error (it would shift every sample after it); runs of
        // spaces or tabs are one separator. A trailing comma is allowed.
        const QList<QByteArray> fields = QByteArray(line).replace(';', ',').split(',');
        QList<QByteArray> parts;
        for (int fi = 0; fi < fields.size(); fi++) {
            const QList<QByteArray> words = fields[fi].simplified().split(' ');
            if (fields[fi].simplified().isEmpty()) {
                if (fields.size() > 1 && fi < fields.size() - 1) {
                    err = path + ": line " + std::to_string(line_no) + ": field "
                        + std::to_string(fi + 1) + " is empty";
                    return false;
                }
                continue;
            }
            parts += words;
        }
        int64_t n = 0;
        row.clear();
        for (const QByteArray& w : parts) {
            bool ok = false;
            const float v = w.toFloat(&ok);
            if (!ok) {
                // A first row of words is a header: skip it.
                if (first_row && n == 0) { n = -1; break; }
                err = path + ": line " + std::to_string(line_no) + ": not a number: " + w.toStdString();
                return false;
            }
            row.push_back(v);
            n++;
        }
        if (n < 0) continue;
        if (n == 0) continue;
        if (n_samples < 0) n_samples = n;
        if (n != n_samples) {
            err = path + ": line " + std::to_string(line_no) + " has " + std::to_string(n)
                + " values, the rows before it " + std::to_string(n_samples);
            return false;
        }
        if (n_samples > std::numeric_limits<int32_t>::max()
            || n_traces == std::numeric_limits<int32_t>::max()) {
            err = path + ": line " + std::to_string(line_no) + ": too many values for one trace set";
            return false;
        }
        // Room for the row, from the first one on for the rest of the file.
        const int64_t row_bytes = std::max<int64_t>(line.size() + 1, 1);
        if (!reserveSamples(samples, n, (in.size() - in.pos()) / row_bytes + 1)) {
            err = path + ": line " + std::to_string(line_no)
                + ": the traces need more memory than is free (a CSV is read whole into memory)";
            return false;
        }
        samples.insert(samples.end(), row.begin(), row.end());
        n_traces++;
    }
    if (n_traces == 0) {
        err = path + ": no rows of numbers";
        return false;
    }
    return true;
}

class CsvWriter : public TraceWriter {
public:
    CsvWriter(const QString& path, int64_t n_samples) : file_(path), n_samples_(n_samples) {}
    bool open(QString& err) {
        if (file_.open(QIODevice::WriteOnly | QIODevice::Text)) return true;
        err = "Cannot write " + file_.fileName();
        return false;
    }
    bool write(const float* samples, const uint8_t*, QString& err) override {
        QByteArray row;
        row.reserve(static_cast<int>(n_samples_ * 12));
        for (int64_t i = 0; i < n_samples_; i++) {
            if (i) row += ',';
            row += QByteArray::number(samples[i], 'g', 9);   // enough for a float32
        }
        row += '\n';
        if (file_.write(row) == row.size()) return true;
        err = "Writing " + file_.fileName() + " failed: " + file_.errorString();
        return false;
    }
    bool finish(QString& err) override {
        if (file_.commit()) return true;   // only now replaces the destination
        err = "Writing " + file_.fileName() + " failed: " + file_.errorString();
        return false;
    }

private:
    QSaveFile file_;   // a cancelled or failed export leaves the destination as it was
    int64_t n_samples_;
};

const RegisterFileFormat reg([] {
    FileFormatInfo f;
    f.id         = "csv";
    f.name       = "CSV (one trace per row)";
    f.extensions = {"csv"};
    f.open       = openCsv;
    f.create     = [](const QString& path, const TraceSetShape& shape,
                      QString& err) -> std::unique_ptr<TraceWriter> {
        auto w = std::make_unique<CsvWriter>(path, shape.num_samples);
        if (!w->open(err)) return nullptr;
        return w;
    };
    return f;
}());

}  // namespace
