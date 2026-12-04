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
#include <cstddef>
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
    // Not "until atEnd()": a /proc file reports size 0, so it is at its end
    // before anything is read.
    for (QByteArray line = f.readLine(); !line.isEmpty(); line = f.readLine())
        if (line.startsWith("MemAvailable:"))
            return line.mid(13).trimmed().split(' ').value(0).toLongLong() * 1024;
    return 0;
}

// Makes room in `samples` for `more` values, growing by half when it has to.
// False if what is needed is more than the memory that is free. (Growing
// keeps the old block until the values are moved over, so the new block is
// what has to fit.)
bool reserveSamples(std::vector<float>& samples, size_t more) {
    const size_t need = samples.size() + more;
    if (need <= samples.capacity()) return true;
    const int64_t free_now = memoryFree();
    const size_t room = free_now > 0 ? static_cast<size_t>(free_now) / sizeof(float)
                                     : std::numeric_limits<size_t>::max();
    if (need > room) return false;
    size_t want = std::max(need, samples.capacity() + samples.capacity() / 2);
    if (want > room) want = need + (room - need) / 2;   // close to the limit: smaller steps
    samples.reserve(want);
    return true;
}

// Room for `rows_left` more rows of `n` values, if that fits: a guess from
// the first row, so nothing is refused because of it.
void reserveAhead(std::vector<float>& samples, int64_t n, int64_t rows_left) {
    if (rows_left <= 0) return;
    const size_t want = samples.size() + static_cast<size_t>(n) * static_cast<size_t>(rows_left);
    if (want <= samples.capacity()) return;
    const int64_t free_now = memoryFree();
    if (free_now > 0 && want > static_cast<size_t>(free_now) / sizeof(float)) return;
    samples.reserve(want);
}

inline bool isBlank(char c) { return c == ' ' || (c >= '\t' && c <= '\r'); }

const char kNoMemory[] = ": the traces need more memory than is free (a CSV is read whole into memory)";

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

// The values of a line go straight into `samples`, each after a check that
// there is room for it, and the line is scanned in place: nothing is built
// per row whose size the file decides, except the line itself, which is
// bounded below.
bool parseCsv(QFile& in, const std::string& path, std::vector<float>& samples,
              int32_t& n_traces, int64_t& n_samples, std::string& err) {
    int line_no = 0;
    qint64 max_line = 0;   // 0: no limit (free memory unknown)
    bool seen_row = false;
    while (!in.atEnd()) {
        // A line is held whole while it is scanned: at most half of what is
        // free (the values of a line take less room than its text).
        // Asked again now and then, not for every line of a long file.
        if (line_no % 1024 == 0) {
            const int64_t free_now = memoryFree();
            max_line = free_now > 0 ? std::max<int64_t>(free_now / 2, 4096) : 0;
        }
        const QByteArray raw = in.readLine(max_line);
        line_no++;
        if (!raw.endsWith('\n') && !in.atEnd()) {   // cut short at max_line
            err = path + ": line " + std::to_string(line_no) + kNoMemory;
            return false;
        }
        const char* p = raw.constData();
        const char* end = p + raw.size();
        while (p < end && isBlank(*p)) p++;
        while (end > p && isBlank(end[-1])) end--;
        if (p == end || *p == '#') continue;
        const bool first_row = !seen_row;   // only the first row may be a header
        seen_row = true;

        // Commas and semicolons separate fields, so an empty field between
        // them is an error (it would shift every sample after it); runs of
        // spaces or tabs are one separator. A trailing comma is allowed.
        const size_t row_start = samples.size();
        int64_t n = 0;
        bool header = false;
        for (int field = 1;; field++) {
            const char* fe = p;
            while (fe < end && *fe != ',' && *fe != ';') fe++;
            bool any = false;
            for (const char* q = p; q < fe;) {
                while (q < fe && isBlank(*q)) q++;
                const char* w = q;
                while (q < fe && !isBlank(*q)) q++;
                if (w == q) break;
                any = true;
                if (header) continue;
                bool ok = false;
                const float v = QByteArray::fromRawData(w, static_cast<int>(q - w)).toFloat(&ok);
                if (!ok) {
                    // A first row of words is a header: skip it.
                    if (first_row && n == 0) { header = true; continue; }
                    err = path + ": line " + std::to_string(line_no) + ": not a number: "
                        + std::string(w, static_cast<size_t>(std::min<ptrdiff_t>(q - w, 40)));
                    return false;
                }
                // A row longer than the ones before it is only counted.
                if (n_samples < 0 || n < n_samples) {
                    if (!reserveSamples(samples, 1)) {
                        err = path + ": line " + std::to_string(line_no) + kNoMemory;
                        return false;
                    }
                    samples.push_back(v);
                }
                n++;
            }
            if (!any && fe < end) {
                err = path + ": line " + std::to_string(line_no) + ": field "
                    + std::to_string(field) + " is empty";
                return false;
            }
            if (fe == end) break;
            p = fe + 1;
        }
        if (header || n == 0) { samples.resize(row_start); continue; }
        const bool first_numbers = n_samples < 0;
        if (first_numbers) n_samples = n;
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
        n_traces++;
        // The rest of the file at once, as this first row predicts it.
        if (first_numbers)
            reserveAhead(samples, n, (in.size() - in.pos()) / std::max<qint64>(raw.size(), 1) + 1);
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
