// CSV traces: one trace per row, the samples as numbers separated by commas
// (reading also takes semicolons, tabs and spaces). No data bytes.
//
// This is also the example of a file format module (docs/modules.md): one
// file with a reader, a writer and a registry entry. Nothing else in the tree
// names it. The entry makes File › Open, drag and drop and "Open Several Files
// as One" accept .csv, and adds "CSV" to File › Export.
//
// A CSV is read whole into memory, so it is for small trace sets.

#include "file_format.h"

#include <QFile>
#include <QSaveFile>
#include <QTextStream>

#include <vector>

namespace {

bool openCsv(TrsFile& f, const std::string& path, std::string& err) {
    QFile in(QString::fromStdString(path));
    if (!in.open(QIODevice::ReadOnly | QIODevice::Text)) {
        err = "Cannot read " + path;
        return false;
    }
    std::vector<float> samples;
    int32_t n_traces = 0;
    int64_t n_samples = -1;
    int line_no = 0;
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
        for (const QByteArray& w : parts) {
            bool ok = false;
            const float v = w.toFloat(&ok);
            if (!ok) {
                // A first row of words is a header: skip it.
                if (first_row && n == 0) { n = -1; break; }
                err = path + ": line " + std::to_string(line_no) + ": not a number: " + w.toStdString();
                return false;
            }
            samples.push_back(v);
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
        n_traces++;
    }
    if (n_traces == 0) {
        err = path + ": no rows of numbers";
        return false;
    }
    return f.openFromArray(samples.data(), n_traces, static_cast<int32_t>(n_samples), path);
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
