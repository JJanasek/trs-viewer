#include "shifts_io.h"
#include "align.h"   // kAlignDiscardShift

#include <QFile>
#include <QStringList>
#include <QTextStream>

#include <map>

// ---------------------------------------------------------------------------
// Writes the (trace,offset) shift table for [first_trace, first_trace +
// shifts.size()) to a CSV file, skipping entries marked kAlignDiscardShift.
// Same format as Align Traces' "Export Shifts…" button (and read back by
// loadShiftsCsv() below / "Load Shifts from File…"). Shared by that button
// and the Chain "Export Shifts" step. Returns false and sets err_out on
// failure.
// ---------------------------------------------------------------------------
bool saveShiftsCsv(const QString& path, int32_t first_trace,
                   const std::vector<int32_t>& shifts, QString& err_out)
{
    QFile f(path);
    if (!f.open(QIODevice::WriteOnly | QIODevice::Text)) {
        err_out = "Cannot create file:\n" + path;
        return false;
    }
    QTextStream out(&f);
    out << "# trs-viewer alignment shifts (trace,offset) — omitted traces were "
           "discarded/excluded\n";
    for (int i = 0; i < static_cast<int>(shifts.size()); i++) {
        int32_t shift = shifts[static_cast<size_t>(i)];
        if (shift == kAlignDiscardShift) continue;   // omit — matches the threshold filter
        out << (first_trace + i) << ',' << shift << '\n';
    }
    f.close();
    return true;
}

// Reads a (trace,offset) shift table written by saveShiftsCsv() above (or by
// hand) — trace numbers missing from the file become kAlignDiscardShift
// within the resulting [min,max] range. Shared by "Load Shifts from File…"
// and the Chain "Load Shifts" step. Returns false and sets err_out on
// failure, including "no valid rows found".
bool loadShiftsCsv(const QString& path, int32_t& first_trace_out,
                   std::vector<int32_t>& shifts_out, QString& err_out,
                   int* bad_lines_out)
{
    QFile f(path);
    if (!f.open(QIODevice::ReadOnly | QIODevice::Text)) {
        err_out = "Cannot open file:\n" + path;
        return false;
    }
    std::map<int32_t, int32_t> pairs;
    QTextStream in(&f);
    int bad_lines = 0;
    while (!in.atEnd()) {
        QString line = in.readLine().trimmed();
        if (line.isEmpty() || line.startsWith('#')) continue;
        QStringList parts = line.split(',');
        bool ok1 = false, ok2 = false;
        if (parts.size() >= 2) {
            int32_t tr  = parts[0].trimmed().toInt(&ok1);
            int32_t off = parts[1].trimmed().toInt(&ok2);
            if (ok1 && ok2) { pairs[tr] = off; continue; }
        }
        bad_lines++;
    }
    f.close();
    if (bad_lines_out) *bad_lines_out = bad_lines;
    if (pairs.empty()) {
        err_out = "No valid \"trace,offset\" rows found in:\n" + path;
        return false;
    }
    int32_t first_tr = pairs.begin()->first;
    int32_t last_tr  = pairs.rbegin()->first;
    shifts_out.assign(static_cast<size_t>(last_tr - first_tr + 1), kAlignDiscardShift);
    for (const auto& kv : pairs) shifts_out[static_cast<size_t>(kv.first - first_tr)] = kv.second;
    first_trace_out = first_tr;
    return true;
}
