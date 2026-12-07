#include "instr_timeline.h"

#include "dsp.h"
#include "npz.h"

#include <QCryptographicHash>
#include <QDateTime>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QHash>
#include <QJsonArray>
#include <QJsonDocument>
#include <QProcess>
#include <QRegularExpression>
#include <QSaveFile>
#include <QStringList>

#include <algorithm>
#include <cmath>
#include <complex>
#include <iterator>
#include <map>
#include <set>
#include <tuple>
#include <unordered_map>

InstrKind classifyMnemonic(const QString& mnemonic) {
    // Thumb-2 suffixes (".w", ".n") and condition codes don't change the kind.
    const QString m = mnemonic.section('.', 0, 0).toLower();
    auto starts = [&m](std::initializer_list<const char*> ps) {
        for (const char* p : ps)
            if (m.startsWith(QLatin1String(p))) return true;
        return false;
    };
    if (starts({"umull", "umlal", "umaal", "smull", "smlal", "mul", "mla", "mls", "smla", "smul",
                "smmul", "smmla", "smuad", "smlad", "udiv", "sdiv"}))
        return InstrKind::Multiply;
    if (starts({"ldr", "ldm", "pop", "vldr", "vldm", "vpop", "ldrex", "lda"})) return InstrKind::Load;
    if (starts({"str", "stm", "push", "vstr", "vstm", "vpush", "strex", "stl"})) return InstrKind::Store;
    if (m == "b" || m == "bl" || m == "blx" || m == "bx" || starts({"cbz", "cbnz", "tbb", "tbh"}) ||
        (m.size() == 3 && m[0] == 'b' && m != "bic" && m != "bfi" && m != "bfc"))
        return InstrKind::Branch;   // b<cc>
    if (starts({"add", "adc", "sub", "sbc", "rsb", "and", "orr", "orn", "eor", "bic", "mov", "mvn",
                "lsl", "lsr", "asr", "ror", "rrx", "cmp", "cmn", "tst", "teq", "uxt", "sxt", "ubfx",
                "sbfx", "bfi", "bfc", "rev", "clz", "adr", "neg"}))
        return InstrKind::Alu;
    return InstrKind::Other;
}

KeyDep keyDepOf(const QString& dep) {
    KeyDep k = KeyDep::None;
    for (const QString& t : dep.split(' ', Qt::SkipEmptyParts)) {
        const QChar c = t.front();
        const KeyDep d = c == 'c' ? KeyDep::Control : c == 'a' ? KeyDep::Address : c == 'v' ? KeyDep::Value : KeyDep::None;
        k = std::max(k, d);
    }
    return k;
}

QString depBits(const QString& dep) {
    QStringList parts;
    for (const QString& t : dep.split(' ', Qt::SkipEmptyParts)) {
        const QChar c = t.front();
        const QString what = c == 'c' ? "control flow" : c == 'a' ? "address" : c == 'v' ? "value" : QString();
        if (what.isEmpty()) continue;
        parts << QString("bit %1 (%2)").arg(t.mid(1), what);
    }
    return parts.isEmpty() ? QString() : "depends on " + parts.join(", ");
}

bool InstrTimeline::depTested(size_t row) const {
    if (!dep_column) return false;
    if (row < rows.size() && rows[row].dep != 0) return true;   // marked: it was compared
    if (dep_ranges.empty()) return !dep_rows_given;   // an old file that doesn't say: all of them
    const auto r = static_cast<int64_t>(row);
    return std::any_of(dep_ranges.begin(), dep_ranges.end(),
                       [r](const auto& x) { return r >= x.first && r < x.second; });
}

int InstrTimeline::rowAtCycle(double cycle) const {
    if (rows.empty() || cycle < 0) return -1;
    const auto it = std::partition_point(rows.begin(), rows.end(),
                                         [cycle](const Row& r) { return static_cast<double>(r.cycle) <= cycle; });
    if (it == rows.begin()) return -1;
    const Row& r = *(it - 1);
    return cycle < static_cast<double>(r.cycle + r.cycles) ? static_cast<int>(it - 1 - rows.begin()) : -1;
}

std::vector<std::pair<int, int>> InstrTimeline::functionRuns() const {
    std::vector<std::pair<int, int>> out;
    for (int i = 0; i < static_cast<int>(rows.size());) {
        int j = i + 1;
        while (j < static_cast<int>(rows.size()) && rows[j].function == rows[i].function && rows[j].call == rows[i].call)
            j++;
        out.emplace_back(i, j);
        i = j;
    }
    return out;
}

int InstrTimeline::stepRow(int row, int delta, bool function) const {
    const int n = static_cast<int>(rows.size());
    if (n == 0) return -1;
    if (row < 0 || row >= n) return delta > 0 ? 0 : n - 1;
    if (!function) return std::clamp(row + delta, 0, n - 1);
    auto same = [this](int a, int b) { return rows[a].function == rows[b].function && rows[a].call == rows[b].call; };
    // Scanning only the runs passed, not the whole timeline: this runs per key press.
    int start = row;
    while (start > 0 && same(start - 1, row)) start--;
    if (delta > 0) {
        int next = row + 1;
        while (next < n && same(next, row)) next++;
        return next < n ? next : start;
    }
    if (start == 0) return 0;
    int prev = start - 1;
    while (prev > 0 && same(prev - 1, start - 1)) prev--;
    return prev;
}

namespace {

// One CSV record: commas separate, "..." quotes, "" is a quote inside.
QStringList splitCsv(const QString& line) {
    QStringList out;
    QString cur;
    bool quoted = false;
    for (int i = 0; i < line.size(); i++) {
        const QChar c = line[i];
        if (quoted) {
            if (c == '"') {
                if (i + 1 < line.size() && line[i + 1] == '"') { cur += '"'; i++; }
                else quoted = false;
            } else {
                cur += c;
            }
        } else if (c == '"') {
            quoted = true;
        } else if (c == ',') {
            out << cur;
            cur.clear();
        } else {
            cur += c;
        }
    }
    out << cur;
    return out;
}

}  // namespace

bool loadTimeline(const QString& path, InstrTimeline& out, QString& err) {
    out = InstrTimeline{};
    QFile f(path);
    if (!f.open(QIODevice::ReadOnly | QIODevice::Text)) {
        err = QString("Cannot open %1: %2").arg(path, f.errorString());
        return false;
    }
    QHash<QString, uint32_t> ids;
    out.strings.push_back(QString());
    ids.insert(QString(), 0);
    auto intern = [&](const QString& s) -> uint32_t {
        auto it = ids.constFind(s);
        if (it != ids.constEnd()) return *it;
        const auto id = static_cast<uint32_t>(out.strings.size());
        out.strings.push_back(s);
        ids.insert(s, id);
        return id;
    };

    // dep and inline are optional (sca-sim-trace --dep-bits, --inline): found by
    // name like the rest, so they need no format change.
    enum Col { Cycle, Cycles, Pc, Mnemonic, Operands, Function, Call, File, Line, Dep, Inline, NCols };
    static const char* kNames[NCols] = {"cycle", "cycles", "pc", "mnemonic", "operands",
                                        "function", "call", "file", "line", "dep", "inline"};
    int col[NCols];
    std::fill(std::begin(col), std::end(col), -1);
    bool have_header = false;
    int64_t line_no = 0;
    while (!f.atEnd()) {
        const QString line = QString::fromUtf8(f.readLine()).trimmed();
        line_no++;
        if (line.isEmpty()) continue;
        if (line.startsWith('#')) {
            const QByteArray js = line.mid(1).trimmed().toUtf8();
            if (js.startsWith('{')) out.meta = QJsonDocument::fromJson(js).object();
            continue;
        }
        const QStringList c = splitCsv(line);
        if (!have_header) {
            for (int k = 0; k < NCols; k++) col[k] = static_cast<int>(c.indexOf(QString::fromLatin1(kNames[k])));
            if (col[Cycle] < 0 || col[Cycles] < 0 || col[Mnemonic] < 0) {
                err = QString("%1 is not an instruction timeline: its header has no cycle, cycles and "
                              "mnemonic columns.").arg(path);
                return false;
            }
            have_header = true;
            out.dep_column = col[Dep] >= 0;
            continue;
        }
        auto field = [&](int k) { return col[k] >= 0 && col[k] < c.size() ? c[col[k]] : QString(); };
        InstrTimeline::Row r;
        bool ok1 = false, ok2 = false;
        r.cycle = field(Cycle).toLongLong(&ok1);
        r.cycles = field(Cycles).toInt(&ok2);
        if (!ok1 || !ok2 || r.cycles < 0 || (!out.rows.empty() && r.cycle < out.rows.back().cycle)) {
            err = QString("%1, line %2: bad cycle or cycles.").arg(path).arg(line_no);
            return false;
        }
        r.pc = static_cast<uint32_t>(field(Pc).toULong(nullptr, 0));
        const QString mn = field(Mnemonic);
        r.mnemonic = intern(mn);
        r.operands = intern(field(Operands));
        r.function = intern(field(Function));
        r.call = field(Call).toInt();
        r.file = intern(field(File));
        r.line = field(Line).toInt();
        r.kind = classifyMnemonic(mn);
        if (col[Inline] >= 0) r.inlined = intern(field(Inline));
        if (col[Dep] >= 0) {
            const QString d = field(Dep);
            r.dep = intern(d);
            r.dep_kind = keyDepOf(d);
        }
        out.rows.push_back(r);
    }
    if (!have_header || out.rows.empty()) {
        err = QString("%1 holds no instructions.").arg(path);
        return false;
    }
    out.total_cycles = out.rows.back().cycle + out.rows.back().cycles;
    if (out.dep_column) {
        const QJsonObject dep = out.meta.value("dep").toObject();
        out.dep_rows_given = dep.contains("rows");
        // A bit whose flip patched nothing (or whose replay failed) was not compared.
        const QJsonArray bits = dep.value("bits").toArray(), patched = dep.value("patched").toArray();
        std::set<QString> unpatched;
        for (qsizetype k = 0; k < bits.size() && k < patched.size(); k++)
            if (patched[k].toInt() == 0) unpatched.insert(QString::number(bits[k].toInt()));
        // Where a flipped bit takes another branch (its 'c' mark) the emulator
        // stops comparing: rows after that were never compared, even though
        // files written before the emulator cut the range there still list
        // the bit's whole iteration. Ending the range here keeps those rows
        // from reading as "tested, no dependency".
        std::map<QString, int64_t> first_c;
        for (size_t i = 0; i < out.rows.size(); i++) {
            if (out.rows[i].dep == 0) continue;
            for (const QString& t : out.str(out.rows[i].dep).split(' ', Qt::SkipEmptyParts))
                if (t.size() > 1 && t.front() == 'c') first_c.emplace(t.mid(1), static_cast<int64_t>(i));
        }
        const QJsonObject ranges = dep.value("rows").toObject();
        for (auto it = ranges.begin(); it != ranges.end(); ++it) {
            if (unpatched.count(it.key())) continue;
            const QJsonArray a = it.value().toArray();
            if (a.size() != 2) continue;
            const int64_t lo = a[0].toInteger();
            int64_t hi = a[1].toInteger();
            if (const auto c = first_c.find(it.key()); c != first_c.end())
                hi = std::min<int64_t>(hi, c->second + 1);   // the 'c' row is the last one compared
            if (lo < hi) out.dep_ranges.emplace_back(static_cast<int>(lo), static_cast<int>(hi));
        }
    }
    return true;
}

double TimelineMap::sampleOf(double cycle) const {
    const size_t n = anchors.size();
    if (n == 0) return origin + samples_per_cycle * cycle;
    if (n == 1) return anchors[0].second + samples_per_cycle * (cycle - anchors[0].first);
    size_t i = static_cast<size_t>(std::partition_point(anchors.begin(), anchors.end(),
                                       [cycle](const auto& a) { return a.first <= cycle; }) - anchors.begin());
    i = std::clamp<size_t>(i, 1, n - 1);   // segment [i-1, i], the nearest one outside
    const auto& a = anchors[i - 1];
    const auto& b = anchors[i];
    return a.second + (cycle - a.first) * (b.second - a.second) / (b.first - a.first);
}

double TimelineMap::cycleOf(double sample) const {
    const size_t n = anchors.size();
    if (samples_per_cycle <= 0) return 0;
    if (n == 0) return (sample - origin) / samples_per_cycle;
    if (n == 1) return anchors[0].first + (sample - anchors[0].second) / samples_per_cycle;
    size_t i = static_cast<size_t>(std::partition_point(anchors.begin(), anchors.end(),
                                       [sample](const auto& a) { return a.second <= sample; }) - anchors.begin());
    i = std::clamp<size_t>(i, 1, n - 1);
    const auto& a = anchors[i - 1];
    const auto& b = anchors[i];
    return a.first + (sample - a.second) * (b.first - a.first) / (b.second - a.second);
}

void TimelineMap::shift(double samples) {
    origin += samples;
    for (auto& a : anchors) a.second += samples;
}

bool TimelineMap::addAnchor(double cycle, double sample) {
    auto copy = anchors;
    copy.erase(std::remove_if(copy.begin(), copy.end(), [cycle](const auto& a) { return a.first == cycle; }),
               copy.end());
    copy.emplace_back(cycle, sample);
    std::sort(copy.begin(), copy.end());
    for (size_t i = 1; i < copy.size(); i++)
        if (copy[i].second <= copy[i - 1].second) return false;
    anchors = std::move(copy);
    return true;
}

AnchorLine anchorLine(const std::vector<std::pair<double, double>>& anchors) {
    AnchorLine out;
    const size_t n = anchors.size();
    if (n < 2) return out;
    // Centred sums: cycles in the millions squared would lose the slope's
    // precision in plain sums of x².
    double mx = 0, my = 0;
    for (const auto& [c, s] : anchors) { mx += c; my += s; }
    mx /= static_cast<double>(n);
    my /= static_cast<double>(n);
    double sxx = 0, sxy = 0;
    for (const auto& [c, s] : anchors) { sxx += (c - mx) * (c - mx); sxy += (c - mx) * (s - my); }
    if (!(sxx > 0)) return out;
    out.slope = sxy / sxx;
    out.intercept = my - out.slope * mx;
    double ss = 0;
    out.residual.reserve(n);
    for (const auto& [c, s] : anchors) {
        const double r = s - (out.intercept + out.slope * c);
        out.residual.push_back(r);
        ss += r * r;
    }
    out.rms = std::sqrt(ss / static_cast<double>(n));
    return out;
}

ClockMeasure measureClock(const float* x, int64_t n, double rate_msps, double guess_mhz, double tol,
                          int64_t max_samples) {
    ClockMeasure out;
    if (!(rate_msps > 0) || !(guess_mhz > 0) || !(tol > 0)) {
        out.why = "the clock and sample rate must be positive";
        return out;
    }
    n = std::min(n, std::max<int64_t>(max_samples, 16));
    if (!x || n < 64) {
        out.why = "the trace is too short";
        return out;
    }
    // Twice the next power of two: the zero padding halves the bin spacing,
    // which keeps the parabola on the narrow Hann peak accurate.
    const int64_t len = nextPow2(n) * 2;
    double mean = 0;
    for (int64_t i = 0; i < n; i++) mean += x[i];
    mean /= static_cast<double>(n);
    std::vector<float> buf(static_cast<size_t>(len), 0.f);
    const std::vector<float> w = windowCoeffs(WindowKind::Hann, n);
    bool flat = true;
    for (int64_t i = 0; i < n; i++) {
        const float v = static_cast<float>(x[i] - mean);
        if (v != 0.f && std::isfinite(v)) flat = false;
        buf[static_cast<size_t>(i)] = std::isfinite(v) ? v * w[static_cast<size_t>(i)] : 0.f;
    }
    if (flat) {
        out.why = "the trace is flat";
        return out;
    }
    std::vector<std::complex<float>> half;
    Fft().forwardReal(buf, half);
    const double bin_mhz = rate_msps / static_cast<double>(len);
    out.resolution_mhz = bin_mhz;
    const int64_t last = static_cast<int64_t>(half.size()) - 1;
    const int64_t lo = std::max<int64_t>(1, static_cast<int64_t>(std::ceil(guess_mhz * (1 - tol) / bin_mhz)));
    const int64_t hi = std::min<int64_t>(last - 1, static_cast<int64_t>(std::floor(guess_mhz * (1 + tol) / bin_mhz)));
    if (hi - lo < 4) {
        out.why = guess_mhz * (1 - tol) >= rate_msps / 2
                      ? "the clock is above half the sample rate: the trace can't show it"
                      : "the band around the clock is too narrow for this trace";
        return out;
    }
    std::vector<double> mag(static_cast<size_t>(hi - lo + 1));
    int64_t k = lo;
    for (int64_t b = lo; b <= hi; b++) {
        mag[static_cast<size_t>(b - lo)] = std::abs(half[static_cast<size_t>(b)]);
        if (mag[static_cast<size_t>(b - lo)] > mag[static_cast<size_t>(k - lo)]) k = b;
    }
    std::vector<double> sorted = mag;
    std::nth_element(sorted.begin(), sorted.begin() + static_cast<std::ptrdiff_t>(sorted.size() / 2), sorted.end());
    const double median = sorted[sorted.size() / 2];
    const double peak = mag[static_cast<size_t>(k - lo)];
    out.prominence_db = median > 0 ? 20 * std::log10(peak / median) : 0;
    // A slope running up to the band's edge, not a line inside it.
    if (k <= lo + 1 || k >= hi - 1) {
        out.why = QString("the strongest frequency in the band is at its edge (%1 MHz): the clock line isn't "
                          "within %2 % of the Clock box").arg(static_cast<double>(k) * bin_mhz, 0, 'f', 4).arg(tol * 100);
        return out;
    }
    const double a = std::log(std::max(1e-30, static_cast<double>(std::abs(half[static_cast<size_t>(k - 1)]))));
    const double b = std::log(std::max(1e-30, peak));
    const double c = std::log(std::max(1e-30, static_cast<double>(std::abs(half[static_cast<size_t>(k + 1)]))));
    const double den = a - 2 * b + c;
    const double delta = den < 0 ? std::clamp(0.5 * (a - c) / den, -0.5, 0.5) : 0.0;
    out.mhz = (static_cast<double>(k) + delta) * bin_mhz;
    return out;
}

// --- Capture folders ---

namespace {

// The sca25519 firmware's trigger regions (crypto/include/sca25519_profiling.h).
int triggerRegion(const QString& name) {
    static const char* kRegions[] = {"none", "full", "init", "prep", "ladder",
                                     "ladder64", "final", "keyupdate", "lambda"};
    for (int i = 0; i < static_cast<int>(std::size(kRegions)); i++)
        if (name == QLatin1String(kRegions[i])) return i;
    return -1;
}

// Trace 0's point from labels.npz, as hex; empty if there is none.
QString firstPointHex(const QString& labels) {
    std::map<std::string, std::vector<uint8_t>> entries;
    QString err;
    if (!loadNpz(labels, entries, err)) return {};
    const auto it = entries.find("point.npy");
    NpyArray a;
    if (it == entries.end() || !parseNpyArray(it->second, a, err) || a.shape.size() != 2 || a.shape[1] != 32 ||
        a.shape[0] < 1 || a.elem_size != 1)
        return {};
    return QByteArray(reinterpret_cast<const char*>(a.payload.data()), 32).toHex();
}

// The firmware .hex of the capture: meta's firmware_hex (in the folder or up
// to two above it), else the one *.hex in the nearest of those folders that
// has any (one named for the platform, when there are several). Several
// candidates, or a named file that is gone: none, and `note` says why — a
// guess would give a confident timeline of the wrong build.
QString findHex(const QDir& dir, const QJsonObject& meta, const QString& platform, QString& note) {
    const QString named = meta.value("firmware_hex").toString();
    QDir d = dir;
    if (!named.isEmpty()) {
        for (int up = 0; up < 3; up++) {
            const QString p = QFileInfo(named).isAbsolute() ? named : d.filePath(named);
            if (QFileInfo::exists(p)) return QFileInfo(p).absoluteFilePath();
            if (!d.cdUp()) break;
        }
        note = QString("meta.json names the firmware %1, which isn't there: pick the ELF.").arg(named);
        return {};
    }
    for (int up = 0; up < 3; up++) {
        const QStringList hexes = d.entryList({"*.hex"}, QDir::Files, QDir::Name);
        if (!hexes.isEmpty()) {
            QStringList named_for = platform.isEmpty() ? hexes : hexes.filter(platform);
            if (named_for.isEmpty()) named_for = hexes;
            if (named_for.size() == 1) return d.absoluteFilePath(named_for.first());
            note = QString("Several firmware files in %1 (%2) and meta.json doesn't say which was "
                           "flashed: pick the ELF.").arg(d.path(), named_for.join(", "));
            return {};
        }
        if (!d.cdUp()) break;
    }
    return {};
}

}  // namespace

bool readCaptureSetup(const QString& path, CaptureSetup& out, QString& err, bool replay) {
    out = {};
    const QDir dir(QFileInfo(path).isDir() ? path : QFileInfo(path).absolutePath());
    QFile f(dir.filePath("meta.json"));
    if (!f.open(QIODevice::ReadOnly)) {
        err = QString("No meta.json in %1.").arg(dir.path());
        return false;
    }
    const QJsonObject meta = QJsonDocument::fromJson(f.readAll()).object();
    const int region = triggerRegion(meta.value("region").toString());
    if (region < 0) {
        err = QString("%1/meta.json has no trigger region this knows.").arg(dir.path());
        return false;
    }
    // capture_pico.py runs the base point unless it set one ('g' flags bit 0)
    const QString point_mode = meta.value("point_mode").toString("random");
    const bool use_point = point_mode == "random" || point_mode == "fixed";
    out.function = use_point ? "crypto_scalarmult_curve25519" : "crypto_scalarmult_base_curve25519";
    // In 'full' the firmware's crypto code never raises the trigger: cmd_go raises it and then
    // makes the call, so the whole call is emulated and cycle 0 (its entry) comes some cycles
    // after the trigger edge (about 75 on the CW308 SAM4S build). A replay measures that lead-in
    // (timeline meta lead_in) and cycle 0 is moved by it when the timeline loads.
    out.window = region == 1 ? "call" : "gate";
    out.platform = meta.value("platform").toString();
    if (meta.contains("presamples")) out.origin = meta.value("presamples").toDouble();
    if (meta.value("sample_rate").toDouble() > 0) out.rate_msps = meta.value("sample_rate").toDouble() / 1e6;

    QString iters;
    if (meta.contains("iter_first")) {
        out.iter_first = meta.value("iter_first").toInt();
        out.iter_last = meta.value("iter_last").toInt(out.iter_first);
        iters = QString(", iterations %1 to %2").arg(out.iter_first).arg(out.iter_last);
    }
    QString what;
    if (replay) {
        const QString d = dir.absolutePath();
        out.args = "--capture " + (d.contains(' ') ? '"' + d + '"' : d);
        what = ", replaying its first good trace (key, PRNG seed, point; add --trace N for another)";
    } else {
        const QString point = firstPointHex(dir.filePath("labels.npz"));
        QStringList args{"--buf", "32", "--buf", point.isEmpty() ? QString("32") : point,
                         "--set", QString("g_sca_trig_region=%1:1").arg(region)};
        if (out.iter_first >= 0)
            args << "--set" << QString("g_sca_trig_first=%1:2").arg(out.iter_first)
                 << "--set" << QString("g_sca_trig_last=%1:2").arg(out.iter_last);
        out.args = args.join(' ');
        what = point.isEmpty() ? QString(", no point in labels.npz (zero point used)") : QString(", trace 0's point");
    }
    out.hex = findHex(dir, meta, out.platform, out.hex_note);
    out.summary = QString("Capture: %1%2%3, trigger at sample %4.")
                      .arg(meta.value("region").toString(), iters, what)
                      .arg(std::isnan(out.origin) ? QString("?") : QString::number(out.origin));
    if (region == 1)
        out.summary += replay ? QString(" In 'full' the trigger rises in cmd_go before the call, so the call "
                                        "starts some cycles later (about 75 on the SAM4S); the emulator "
                                        "measures this and cycle 0 moves by it when the timeline loads.")
                              : QString(" In 'full' the trigger rises in cmd_go before the call, so the call "
                                        "starts some cycles later (about 75 on the SAM4S): add them to "
                                        "Trigger latency, or pin an anchor.");
    return true;
}

namespace {

using Image = std::map<uint32_t, uint8_t>;

bool readIntelHex(const QString& path, Image& img) {
    QFile f(path);
    if (!f.open(QIODevice::ReadOnly | QIODevice::Text)) return false;
    uint32_t base = 0;
    while (!f.atEnd()) {
        const QByteArray line = f.readLine().trimmed();
        if (line.isEmpty()) continue;
        if (line[0] != ':') return false;
        const QByteArray b = QByteArray::fromHex(line.mid(1));
        if (b.size() < 5 || b.size() != 5 + static_cast<uint8_t>(b[0])) return false;
        const int n = static_cast<uint8_t>(b[0]);
        const uint32_t off = (static_cast<uint8_t>(b[1]) << 8) | static_cast<uint8_t>(b[2]);
        const auto word = [&b] { return (static_cast<uint32_t>(static_cast<uint8_t>(b[4])) << 8) |
                                        static_cast<uint8_t>(b[5]); };
        switch (static_cast<uint8_t>(b[3])) {
        case 0: for (int i = 0; i < n; i++) img[base + off + i] = static_cast<uint8_t>(b[4 + i]); break;
        case 1: return true;
        case 2: if (n != 2) return false; base = word() << 4; break;
        case 4: if (n != 2) return false; base = word() << 16; break;
        default: break;   // start addresses
        }
    }
    return true;
}

// The bytes an ELF32 (little-endian) loads, at their load addresses.
bool readElfImage(const QString& path, Image& img) {
    QFile f(path);
    if (!f.open(QIODevice::ReadOnly)) return false;
    const QByteArray e = f.readAll();
    const auto u16 = [&e](qsizetype o) { return static_cast<uint32_t>(static_cast<uint8_t>(e[o])) |
                                                static_cast<uint32_t>(static_cast<uint8_t>(e[o + 1])) << 8; };
    const auto u32 = [&](qsizetype o) { return u16(o) | u16(o + 2) << 16; };
    if (e.size() < 52 || !e.startsWith("\x7f" "ELF") || e[4] != 1 || e[5] != 1) return false;
    const uint32_t phoff = u32(0x1c), phentsize = u16(0x2a), phnum = u16(0x2c);
    for (uint32_t i = 0; i < phnum; i++) {
        const qsizetype ph = static_cast<qsizetype>(phoff) + static_cast<qsizetype>(i) * phentsize;
        if (ph + 32 > e.size()) return false;
        if (u32(ph) != 1) continue;   // PT_LOAD
        const uint32_t off = u32(ph + 4), paddr = u32(ph + 12), filesz = u32(ph + 16);
        if (static_cast<qsizetype>(off) + filesz > e.size()) return false;
        for (uint32_t k = 0; k < filesz; k++) img[paddr + k] = static_cast<uint8_t>(e[off + k]);
    }
    return true;
}

}  // namespace

bool elfMatchesHex(const QString& elf, const QString& hex) {
    Image a, b;
    return readIntelHex(hex, a) && readElfImage(elf, b) && !a.empty() && a == b;
}

// --- Scoring a result curve ---

RowScores scoreRows(const InstrTimeline& tl, const TimelineMap& map, const float* curve, int64_t n,
                    double raw_offset, double lag_cycles) {
    const size_t nr = tl.rows.size();
    RowScores out;
    out.score.assign(nr, std::numeric_limits<float>::quiet_NaN());
    out.peak.assign(nr, -1);
    out.samples.assign(nr, 0);
    out.samples_per_cycle = map.samples_per_cycle;
    if (!curve || n <= 0 || nr == 0 || map.samples_per_cycle <= 0) return out;
    const double c_first = static_cast<double>(tl.rows.front().cycle) + lag_cycles;
    const double c_last = static_cast<double>(tl.total_cycles) + lag_cycles;
    const int64_t s0 = std::max<int64_t>(0, static_cast<int64_t>(std::floor(map.sampleOf(c_first) - raw_offset)));
    const int64_t s1 = std::min<int64_t>(n, static_cast<int64_t>(std::ceil(map.sampleOf(c_last) - raw_offset)));
    // Samples map to growing cycles, so the row only moves forward: a sweep,
    // not a search per sample (timelines of a whole call have millions of rows).
    size_t r = 0;
    for (int64_t s = s0; s < s1; s++) {
        const double c = map.cycleOf(static_cast<double>(s) + raw_offset) - lag_cycles;
        while (r + 1 < nr && static_cast<double>(tl.rows[r + 1].cycle) <= c) r++;
        const auto& row = tl.rows[r];
        if (c < static_cast<double>(row.cycle) || c >= static_cast<double>(row.cycle + row.cycles)) continue;
        const float v = std::fabs(curve[s]);
        if (!std::isfinite(v)) continue;
        out.samples[r]++;
        if (out.peak[r] < 0 || v > out.score[r]) {
            out.score[r] = v;
            out.peak[r] = s + static_cast<int64_t>(std::llround(raw_offset));
        }
    }
    return out;
}

// --- The values sidecar ---

namespace {

const char* kValuesFormat = "scasim-timeline-values";
constexpr int kValuesVersion = 1;

// Entry `name` of a sidecar as a vector of T: 1-D, `rows` long when rows >= 0,
// integer, and every element fitting T. Missing: false with err unless
// `optional` (then out is left empty and true is returned).
template <typename T>
bool valuesColumn(const std::map<std::string, std::vector<uint8_t>>& e, const char* name, int64_t rows,
                  std::vector<T>& out, QString& err, bool optional = false) {
    out.clear();
    auto it = e.find(std::string(name) + ".npy");
    if (it == e.end()) it = e.find(name);
    if (it == e.end()) {
        if (optional) return true;
        err = QString("it has no %1 column").arg(name);
        return false;
    }
    NpyArray a;
    if (!parseNpyArray(it->second, a, err)) {
        err = QString("its %1 column can't be read: %2").arg(name, err);
        return false;
    }
    if (a.shape.size() != 1 || a.is_float || a.fortran_order || (rows >= 0 && a.shape[0] != rows)) {
        err = QString("its %1 column has the wrong shape or type").arg(name);
        return false;
    }
    const int64_t n = a.shape[0];
    out.resize(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; i++) {
        const int64_t v = npyElementAsInt64(a, i);
        if (v < static_cast<int64_t>(std::numeric_limits<T>::min()) ||
            v > static_cast<int64_t>(std::numeric_limits<T>::max())) {
            err = QString("its %1 column holds %2, out of range").arg(name).arg(v);
            out.clear();
            return false;
        }
        out[static_cast<size_t>(i)] = static_cast<T>(v);
    }
    return true;
}

QString hex32(uint32_t v) { return QString("0x%1").arg(v, 8, 16, QChar('0')); }

}  // namespace

QString timelineValuesPath(const QString& csv_path, const InstrTimeline& tl) {
    const QJsonValue v = tl.meta.value("values");
    if (!v.isObject()) return {};
    QString file = v.toObject().value("file").toString();
    if (file.isEmpty()) {
        // As the emulator names it: x.timeline.csv -> x.timeline.values.npz.
        file = QFileInfo(csv_path).fileName();
        if (file.endsWith(".csv", Qt::CaseInsensitive)) file.chop(4);
        file += ".values.npz";
    }
    // Only the name: the folder is the CSV's, so a timeline moved with its
    // sidecar still finds it, and a meta can't point elsewhere.
    return QFileInfo(csv_path).dir().filePath(QFileInfo(file).fileName());
}

bool loadTimelineValues(const QString& path, const InstrTimeline& tl, TimelineValues& out, QString& err) {
    out = TimelineValues{};
    const QJsonObject want = tl.meta.value("values").toObject();
    if (const QString sha = want.value("sha256").toString(); !sha.isEmpty()) {
        const QString got = fileSha256(path);
        if (got.isEmpty()) {
            err = QString("Cannot read %1.").arg(path);
            return false;
        }
        if (got.compare(sha, Qt::CaseInsensitive) != 0) {
            err = QString("%1 has changed since the timeline was written (another emulation?).")
                      .arg(QFileInfo(path).fileName());
            return false;
        }
    }
    std::map<std::string, std::vector<uint8_t>> e;
    if (!loadNpz(path, e, err)) return false;
    auto bad = [&](const QString& why) {
        err = QString("%1 isn't a values file for this timeline: %2.").arg(QFileInfo(path).fileName(), why);
        out = TimelineValues{};
        return false;
    };
    std::vector<uint8_t> meta_bytes;
    QString col_err;
    if (!valuesColumn(e, "meta", -1, meta_bytes, col_err)) return bad(col_err);
    QJsonParseError pe{};
    const QJsonDocument doc = QJsonDocument::fromJson(
        QByteArray(reinterpret_cast<const char*>(meta_bytes.data()), static_cast<int>(meta_bytes.size())), &pe);
    if (!doc.isObject()) return bad("its meta isn't JSON");
    const QJsonObject m = doc.object();
    if (m.value("format").toString() != kValuesFormat) return bad("another format");
    if (m.value("version").toInt(0) > kValuesVersion)
        return bad(QString("version %1, newer than this viewer reads (%2)")
                       .arg(m.value("version").toInt()).arg(kValuesVersion));
    const auto rows = static_cast<int64_t>(tl.rows.size());
    if (static_cast<int64_t>(m.value("rows").toDouble(-1)) != rows)
        return bad(QString("%1 rows, the timeline %2").arg(m.value("rows").toDouble(-1)).arg(rows));
    const QString key = m.value("key").toString(), tl_key = tl.meta.value("key").toString();
    if (!key.isEmpty() && !tl_key.isEmpty() && key != tl_key) return bad("written for another emulation (key)");
    for (const auto& n : m.value("reg_names").toArray()) out.reg_names << n.toString();

    if (!valuesColumn(e, "reg", rows, out.reg, col_err) || !valuesColumn(e, "val", rows, out.val, col_err) ||
        !valuesColumn(e, "prev", rows, out.prev, col_err) || !valuesColumn(e, "access", rows, out.access, col_err) ||
        !valuesColumn(e, "addr", rows, out.addr, col_err) || !valuesColumn(e, "data", rows, out.data, col_err) ||
        !valuesColumn(e, "hw", rows, out.hw, col_err) || !valuesColumn(e, "hd", rows, out.hd, col_err) ||
        !valuesColumn(e, "reg2", rows, out.reg2, col_err, true) ||
        !valuesColumn(e, "val2", rows, out.val2, col_err, true) ||
        !valuesColumn(e, "prev2", rows, out.prev2, col_err, true))
        return bad(col_err);
    // The file says which value means "wrote nothing"; kept here as kNone.
    if (const int none = m.value("no_value").toInt(TimelineValues::kNone); none != TimelineValues::kNone)
        for (auto* col : {&out.hw, &out.hd})
            for (auto& x : *col)
                if (x == none) x = TimelineValues::kNone;
    // reg2 without its values is no use: dropped together.
    if (out.reg2.empty() || out.val2.empty() || out.prev2.empty()) {
        out.reg2.clear();
        out.val2.clear();
        out.prev2.clear();
    }

    // The tables: their own length, the same for each column of one.
    auto table = [&](const char* row_col, std::vector<int32_t>& row_out, auto&&... cols) {
        if (!valuesColumn(e, row_col, -1, row_out, col_err, true)) return false;
        const auto n = static_cast<int64_t>(row_out.size());
        bool ok = true;
        ((ok = ok && valuesColumn(e, cols.first, n, cols.second, col_err, n == 0)), ...);
        if (!ok) return false;
        for (size_t i = 0; i < row_out.size(); i++)
            if (row_out[i] < 0 || row_out[i] >= rows || (i > 0 && row_out[i] < row_out[i - 1])) {
                col_err = QString("its %1 isn't sorted rows of the timeline").arg(row_col);
                return false;
            }
        return true;
    };
    if (!table("beat_row", out.beat_row, std::pair<const char*, std::vector<uint8_t>&>{"beat_access", out.beat_access},
               std::pair<const char*, std::vector<uint32_t>&>{"beat_addr", out.beat_addr},
               std::pair<const char*, std::vector<uint32_t>&>{"beat_data", out.beat_data}) ||
        !table("rw_row", out.rw_row, std::pair<const char*, std::vector<int16_t>&>{"rw_reg", out.rw_reg},
               std::pair<const char*, std::vector<uint32_t>&>{"rw_val", out.rw_val},
               std::pair<const char*, std::vector<uint32_t>&>{"rw_prev", out.rw_prev}))
        return bad(col_err);
    return true;
}

bool attachTimelineValues(const QString& csv_path, InstrTimeline& tl, QString& note) {
    note.clear();
    tl.values.reset();
    const QString path = timelineValuesPath(csv_path, tl);
    if (path.isEmpty()) return false;
    if (!QFileInfo::exists(path)) {
        note = QString("Its values file %1 is missing: hover values and the predicted curve are off.")
                   .arg(QFileInfo(path).fileName());
        return false;
    }
    auto v = std::make_shared<TimelineValues>();
    QString err;
    if (!loadTimelineValues(path, tl, *v, err)) {
        note = err + " Hover values and the predicted curve are off.";
        return false;
    }
    tl.values = std::move(v);
    return true;
}

QStringList rowValueLines(const InstrTimeline& tl, size_t row, int max_items) {
    QStringList out;
    if (!tl.hasValues() || row >= tl.rows.size()) return out;
    const TimelineValues& v = *tl.values;
    // Register writes: the full table when there is one (a pop writes up to
    // nine), else the first two destinations.
    QStringList writes;
    int more = 0;
    auto write = [&](int16_t r, uint32_t now, uint32_t was) {
        if (writes.size() >= max_items) {
            more++;
            return;
        }
        writes << QString("%1 = %2 (was %3)").arg(v.regName(r), hex32(now), hex32(was));
    };
    if (!v.rw_row.empty()) {
        auto it = std::lower_bound(v.rw_row.begin(), v.rw_row.end(), static_cast<int32_t>(row));
        for (size_t k = static_cast<size_t>(it - v.rw_row.begin()); k < v.rw_row.size() && v.rw_row[k] == static_cast<int32_t>(row); k++)
            write(v.rw_reg[k], v.rw_val[k], v.rw_prev[k]);
    } else {
        if (v.reg[row] >= 0) write(v.reg[row], v.val[row], v.prev[row]);
        if (!v.reg2.empty() && v.reg2[row] >= 0) write(v.reg2[row], v.val2[row], v.prev2[row]);
    }
    if (!writes.isEmpty())
        out << "writes " + writes.join(", ") + (more ? QString(", … %1 more").arg(more) : QString());
    // Bus beats: every one when the table is there, else the last.
    QStringList beats;
    more = 0;
    auto beat = [&](uint8_t acc, uint32_t addr, uint32_t data) {
        if (acc != 1 && acc != 2) return;
        if (beats.size() >= max_items) {
            more++;
            return;
        }
        beats << QString("%1 [%2] = %3").arg(acc == 1 ? "loads" : "stores", hex32(addr), hex32(data));
    };
    if (!v.beat_row.empty()) {
        auto it = std::lower_bound(v.beat_row.begin(), v.beat_row.end(), static_cast<int32_t>(row));
        for (size_t k = static_cast<size_t>(it - v.beat_row.begin()); k < v.beat_row.size() && v.beat_row[k] == static_cast<int32_t>(row); k++)
            beat(v.beat_access[k], v.beat_addr[k], v.beat_data[k]);
    } else {
        beat(v.access[row], v.addr[row], v.data[row]);
    }
    if (!beats.isEmpty()) out << beats.join(", ") + (more ? QString(", … %1 more").arg(more) : QString());
    QStringList hwhd;
    if (v.hw[row] != TimelineValues::kNone) hwhd << QString("HW %1").arg(v.hw[row]);
    if (v.hd[row] != TimelineValues::kNone) hwhd << QString("HD %1").arg(v.hd[row]);
    if (!hwhd.isEmpty()) out << hwhd.join(", ");
    return out;
}

std::vector<float> predictedLeakage(const InstrTimeline& tl, const TimelineMap& map, int64_t n, double raw_offset,
                                    double lag_cycles, bool distance) {
    std::vector<float> out;
    if (!tl.hasValues() || n <= 0) return out;
    out.assign(static_cast<size_t>(n), std::numeric_limits<float>::quiet_NaN());
    const size_t nr = tl.rows.size();
    if (nr == 0 || map.samples_per_cycle <= 0) return out;
    const std::vector<uint16_t>& w = distance ? tl.values->hd : tl.values->hw;
    // The same sweep as scoreRows, so a sample's predicted value is that of
    // the row its measured value is credited to.
    const double c_first = static_cast<double>(tl.rows.front().cycle) + lag_cycles;
    const double c_last = static_cast<double>(tl.total_cycles) + lag_cycles;
    const int64_t s0 = std::max<int64_t>(0, static_cast<int64_t>(std::floor(map.sampleOf(c_first) - raw_offset)));
    const int64_t s1 = std::min<int64_t>(n, static_cast<int64_t>(std::ceil(map.sampleOf(c_last) - raw_offset)));
    size_t r = 0;
    for (int64_t s = s0; s < s1; s++) {
        const double c = map.cycleOf(static_cast<double>(s) + raw_offset) - lag_cycles;
        while (r + 1 < nr && static_cast<double>(tl.rows[r + 1].cycle) <= c) r++;
        const auto& row = tl.rows[r];
        if (c < static_cast<double>(row.cycle) || c >= static_cast<double>(row.cycle + row.cycles)) continue;
        if (w[r] != TimelineValues::kNone) out[static_cast<size_t>(s)] = static_cast<float>(w[r]);
    }
    return out;
}

PredictedFit fitPredicted(const std::vector<float>& pred, const float* curve, int64_t n) {
    PredictedFit f;
    if (!curve) return f;
    const int64_t m = std::min<int64_t>(n, static_cast<int64_t>(pred.size()));
    // Two passes (means, then deviations): one-pass sums lose the slope of a
    // small signal on a large offset (a trace in ADC counts) to cancellation.
    double sx = 0, sy = 0;
    int64_t k = 0;
    for (int64_t i = 0; i < m; i++)
        if (std::isfinite(pred[static_cast<size_t>(i)]) && std::isfinite(curve[i])) {
            sx += pred[static_cast<size_t>(i)];
            sy += curve[i];
            k++;
        }
    f.samples = k;
    if (k < 2) return f;
    const double mx = sx / static_cast<double>(k), my = sy / static_cast<double>(k);
    double sxx = 0, syy = 0, sxy = 0;
    for (int64_t i = 0; i < m; i++)
        if (std::isfinite(pred[static_cast<size_t>(i)]) && std::isfinite(curve[i])) {
            const double dx = pred[static_cast<size_t>(i)] - mx, dy = curve[i] - my;
            sxx += dx * dx;
            syy += dy * dy;
            sxy += dx * dy;
        }
    if (sxx <= 0) {
        f.offset = my;
        return f;
    }
    f.scale = sxy / sxx;
    f.offset = my - f.scale * mx;
    if (syy > 0) f.r = sxy / std::sqrt(sxx * syy);
    return f;
}

// --- How large a value is by chance ---

CurveKind curveKindOf(const QString& y_label) {
    const QString l = y_label.trimmed().toLower();
    // The labels the result tabs set: "t-value", "|t|-value", a POI tab's
    // method ("T", "SNR", "CORR", "SOSD", "F", ...), a distance-correlation
    // z ("dcor z (≈ |t|)"), "Correlation r" (CPA), "SNR" and "|μ/σ|" (SNR tabs).
    if (l.contains("t-value") || l == "t" || l.contains("|t|")) return CurveKind::TTest;
    if (l.contains("snr") || l.contains(QString::fromUtf8("μ/σ")) || l == "sosd" || l == "f")
        return CurveKind::Snr;
    if (l.contains("correlation") || l == "corr" || l == "ncc") return CurveKind::Correlation;
    return CurveKind::Other;
}

QString curveKindName(CurveKind kind) {
    switch (kind) {
    case CurveKind::TTest: return "t-test";
    case CurveKind::Snr: return "SNR";
    case CurveKind::Correlation: return "correlation";
    case CurveKind::Other: return "other";
    }
    return "other";
}

namespace {

// The median of v (v is reordered). NaN when empty.
double medianOf(std::vector<float>& v) {
    if (v.empty()) return std::numeric_limits<double>::quiet_NaN();
    auto mid = v.begin() + static_cast<std::ptrdiff_t>(v.size() / 2);
    std::nth_element(v.begin(), mid, v.end());
    return *mid;
}

// Natural log of the upper tail P(Z > z) of a standard normal. erfc
// underflows near z = 27, where the leading terms of the asymptotic series
// are already exact to double precision for what is shown.
double logUpperTail(double z) {
    if (z < 20) return std::log(0.5 * std::erfc(z / std::sqrt(2.0)));
    const double z2 = z * z;
    return -0.5 * z2 - std::log(z) - 0.5 * std::log(2 * M_PI) + std::log1p(-1 / z2 + 3 / (z2 * z2));
}

// log p of one null value reaching `value` (two-sided on |value - centre| for a signed curve).
double logSingleP(const NullModel& m, double value) {
    const double z = (value - m.centre) / m.sigma;
    if (m.two_sided) return std::min(0.0, std::log(2.0) + logUpperTail(std::fabs(z)));
    return logUpperTail(z);
}

}  // namespace

NullModel nullModelFor(CurveKind kind, const float* curve, int64_t n) {
    NullModel m;
    if (kind == CurveKind::TTest) {
        m.sigma = 1;   // Welch's t is standard normal under no leak (many traces)
        return m;
    }
    if (!curve || n <= 0) return m;
    std::vector<float> v;
    v.reserve(static_cast<size_t>(n));
    bool negative = false;
    for (int64_t i = 0; i < n; i++)
        if (std::isfinite(curve[i])) {
            v.push_back(curve[i]);
            negative |= curve[i] < 0;
        }
    if (v.empty()) return m;
    // 0.6745 = the median of |Z|, 1.4826 = 1 / 0.6745: robust estimates of
    // the standard deviation that ignore the few leaking samples.
    if (negative || kind == CurveKind::Correlation) {
        for (float& x : v) x = std::fabs(x);
        m.sigma = medianOf(v) / 0.6745;
        return m;
    }
    m.two_sided = false;
    m.centre = medianOf(v);
    for (float& x : v) x = static_cast<float>(std::fabs(x - m.centre));
    m.sigma = 1.4826 * medianOf(v);
    return m;
}

double nullThreshold(const NullModel& m, double z) {
    if (!m.valid()) return std::numeric_limits<double>::quiet_NaN();
    return m.centre + z * m.sigma;
}

double effectiveLooks(double samples, double samples_per_cycle) {
    if (!(samples > 0)) return 1;
    return std::max(1.0, samples / std::max(1.0, samples_per_cycle));
}

double correctedLog10P(const NullModel& m, double value, double looks) {
    if (!m.valid() || !std::isfinite(value)) return 0;
    looks = std::max(1.0, looks);
    const double lp = logSingleP(m, value);
    double lc;   // log of 1 - (1 - p)^looks
    if (lp + std::log(looks) < -20) {
        lc = lp + std::log(looks);   // p small: looks * p, without losing it to rounding
    } else {
        const double p = std::exp(lp);
        lc = std::log(-std::expm1(looks * std::log1p(-std::min(p, 1.0 - 1e-16))));
    }
    const double r = -lc / std::log(10.0);
    return r > 1e-12 ? r : 0.0;   // p = 1 up to rounding: nothing to see
}

double nullMax(const NullModel& m, double looks, double p) {
    if (!m.valid() || !(p > 0 && p < 1)) return std::numeric_limits<double>::quiet_NaN();
    looks = std::max(1.0, looks);
    // One value's p such that the max of `looks` stays under with 1 - p:
    // (1 - p1)^looks = 1 - p, then the value whose tail is p1 (by bisection:
    // the tail falls monotonically).
    const double target = std::log(-std::expm1(std::log1p(-p) / looks));
    double lo = m.two_sided ? 0 : -40, hi = 40;
    for (int i = 0; i < 100; i++) {
        const double z = 0.5 * (lo + hi);
        if (logSingleP(m, m.centre + z * m.sigma) > target) lo = z;
        else hi = z;
    }
    return m.centre + 0.5 * (lo + hi) * m.sigma;
}

namespace {

// The rows of the exact iteration heads the emulator wrote (meta "iterations":
// bit, row, cycle per iteration, sca-sim-trace with one marked function), and
// that function (meta "marks_for"). False when the file has none, or they
// don't fit its rows: out of order, another cycle than the row's, or not one
// head before each call of the marked function and after the call before.
bool exactIterationHeads(const InstrTimeline& tl, uint32_t& fn, std::vector<size_t>& heads) {
    const QJsonArray its = tl.meta.value("iterations").toArray();
    const QJsonArray marked = tl.meta.value("marks_for").toArray();
    if (its.isEmpty() || marked.size() != 1) return false;
    const QString name = marked[0].toString();
    if (name.isEmpty()) return false;
    const auto it = std::find(tl.strings.begin(), tl.strings.end(), name);
    if (it == tl.strings.end()) return false;
    fn = static_cast<uint32_t>(it - tl.strings.begin());
    heads.clear();
    for (const auto& v : its) {
        const QJsonObject o = v.toObject();
        const double row = o.value("row").toDouble(-1);
        if (row < 0 || row >= static_cast<double>(tl.rows.size()) || row != std::floor(row)) return false;
        const auto r = static_cast<size_t>(row);
        if (!heads.empty() && r <= heads.back()) return false;
        if (o.contains("cycle") && o.value("cycle").toDouble(-1) != static_cast<double>(tl.rows[r].cycle))
            return false;
        heads.push_back(r);
    }
    std::vector<size_t> calls;   // the first row of each call of fn
    std::set<int32_t> seen;
    for (size_t i = 0; i < tl.rows.size(); i++)
        if (tl.rows[i].function == fn && seen.insert(tl.rows[i].call).second) calls.push_back(i);
    if (calls.size() != heads.size()) return false;
    for (size_t k = 0; k < heads.size(); k++)
        if (heads[k] > calls[k] || (k > 0 && heads[k] <= calls[k - 1])) return false;
    return true;
}

}  // namespace

std::vector<int> iterationOfRows(const InstrTimeline& tl, uint32_t period_fn, bool window_starts_iteration) {
    const size_t nr = tl.rows.size();
    std::vector<int> iter(nr, -1);
    if (period_fn == 0) return iter;
    auto number = [&iter, nr](const std::vector<size_t>& bounds) {
        size_t k = 0;   // boundaries passed
        for (size_t i = 0; i < nr; i++) {
            while (k < bounds.size() && bounds[k] <= i) k++;
            iter[i] = static_cast<int>(k) - 1;
        }
    };
    // The emulator's own heads, where they are for this function: exact, with
    // no guessing at how far into an iteration its call comes.
    uint32_t exact_fn = 0;
    std::vector<size_t> exact;
    if (exactIterationHeads(tl, exact_fn, exact) && exact_fn == period_fn) {
        // A window that opens in an iteration: the rows before its head (the
        // rest of the trigger call) are that iteration's.
        if (window_starts_iteration) exact[0] = 0;
        number(exact);
        return iter;
    }
    // Rows that begin a call: a (function, call) not seen before. Returning
    // into a function from a callee keeps its call number.
    std::vector<char> starts_call(nr, 0);
    std::set<std::pair<uint32_t, int32_t>> seen;
    std::vector<size_t> heads;   // rows where a call of period_fn begins
    for (size_t i = 0; i < nr; i++) {
        const auto& r = tl.rows[i];
        starts_call[i] = seen.insert({r.function, r.call}).second;
        if (starts_call[i] && r.function == period_fn) heads.push_back(i);
    }
    if (heads.empty()) return iter;
    std::vector<size_t> bounds = heads;
    if (window_starts_iteration) {
        auto cycle = [&tl](size_t i) { return tl.rows[i].cycle; };
        int64_t spacing = std::numeric_limits<int64_t>::max();
        for (size_t k = 1; k < heads.size(); k++) spacing = std::min(spacing, cycle(heads[k]) - cycle(heads[k - 1]));
        const int64_t pre = cycle(heads[0]) - tl.rows.front().cycle;
        if (pre < spacing) {   // else the window opens well before the loop: a prologue
            // Each iteration's lead-in is about as long as the first one's, which
            // also holds the trigger code: move the boundary on to where a call
            // begins, so the call running across it stays in its own iteration.
            bounds[0] = 0;
            for (size_t k = 1; k < heads.size(); k++) {
                const int64_t at = cycle(heads[k]) - pre;
                size_t i = static_cast<size_t>(std::partition_point(tl.rows.begin(), tl.rows.end(),
                               [at](const InstrTimeline::Row& r) { return r.cycle < at; }) - tl.rows.begin());
                i = std::max(i, bounds[k - 1] + 1);
                while (i < heads[k] && !starts_call[i]) i++;
                bounds[k] = std::min(i, heads[k]);
            }
        }
    }
    number(bounds);
    return iter;
}

std::vector<int> iterationHeads(const std::vector<int>& iter) {
    std::vector<int> out;
    for (size_t i = 0; i < iter.size(); i++)
        if (iter[i] >= 0 && (i == 0 || iter[i] != iter[i - 1])) out.push_back(static_cast<int>(i));
    return out;
}

uint32_t guessPeriodFunction(const InstrTimeline& tl, int expected) {
    if (expected <= 0) return 0;
    // The function the emulator found the exact heads for, when it ran that often.
    uint32_t exact_fn = 0;
    std::vector<size_t> exact;
    if (exactIterationHeads(tl, exact_fn, exact) && exact.size() == static_cast<size_t>(expected)) return exact_fn;
    // Each call's extent, from its first row to the end of its last (callees included).
    std::map<std::pair<uint32_t, int32_t>, std::pair<int64_t, int64_t>> calls;
    for (const auto& r : tl.rows) {
        if (r.function == 0) continue;
        auto [it, fresh] = calls.try_emplace({r.function, r.call}, r.cycle, r.cycle + r.cycles);
        if (!fresh) it->second.second = std::max(it->second.second, r.cycle + r.cycles);
    }
    std::map<uint32_t, std::pair<int, int64_t>> per_fn;   // calls, cycles covered
    for (const auto& [k, ext] : calls) {
        auto& f = per_fn[k.first];
        f.first++;
        f.second += ext.second - ext.first;
    }
    uint32_t best = 0;
    int64_t best_cover = -1;
    bool tie = false;
    for (const auto& [fn, f] : per_fn) {
        if (f.first != expected) continue;
        if (f.second > best_cover) { best = fn; best_cover = f.second; tie = false; }
        else if (f.second == best_cover) tie = true;
    }
    return tie ? 0 : best;
}

bool timelineIterations(const InstrTimeline& tl, int& first, int& last) {
    bool have_first = false, have_last = false;
    for (const auto& v : tl.meta.value("set").toArray()) {
        const QString spec = v.toString();
        const QString name = spec.section('=', 0, 0).trimmed();
        bool ok = false;
        const int value = spec.section('=', 1).section(':', 0, 0).toInt(&ok, 0);
        if (!ok) continue;
        if (name == "g_sca_trig_first") { first = value; have_first = true; }
        if (name == "g_sca_trig_last") { last = value; have_last = true; }
    }
    if (have_first && !have_last) last = first;
    const QJsonObject replay = tl.meta.value("replay").toObject();
    if (!have_first && replay.contains("first")) {
        first = replay.value("first").toInt();
        last = replay.value("last").toInt(first);
        return true;
    }
    return have_first;
}

uint64_t rankKey(const InstrTimeline& tl, size_t i, RankBy by, bool have_pc) {
    const auto& r = tl.rows[i];
    const uint64_t row = i, pc = uint64_t{1} << 62 | r.pc;
    switch (by) {
    case RankBy::Execution: return row;
    case RankBy::Pc: return have_pc ? pc : row;
    case RankBy::SourceLine:
        if (r.line > 0) return uint64_t{2} << 62 | uint64_t{r.file} << 32 | static_cast<uint32_t>(r.line);
        return have_pc ? pc : row;
    case RankBy::Function: return uint64_t{3} << 62 | r.function;
    }
    return row;
}

bool timelineHasPc(const InstrTimeline& tl) {
    return std::any_of(tl.rows.begin(), tl.rows.end(), [](const auto& r) { return r.pc != 0; });
}

std::vector<RankGroup> rankGroups(const InstrTimeline& tl, const RowScores& s, RankBy by,
                                  const std::vector<int>& iter, int n_iter, float threshold, RankAgg agg,
                                  const NullModel* null) {
    const bool have_pc = timelineHasPc(tl);
    // A hand-built RowScores may lack the counts: each row is then one look.
    const bool have_counts = s.samples.size() == s.score.size();
    auto looksOf = [&](size_t i) {
        return have_counts ? effectiveLooks(s.samples[i], s.samples_per_cycle) : 1.0;
    };
    auto key = [&](size_t i) { return rankKey(tl, i, by, have_pc); };
    std::unordered_map<uint64_t, size_t> index;
    std::vector<RankGroup> groups;
    const size_t nr = std::min(tl.rows.size(), s.score.size());
    for (size_t i = 0; i < nr; i++) {
        const float v = s.score[i];
        if (!std::isfinite(v)) continue;
        const uint64_t kk = key(i);
        auto [it, fresh] = index.try_emplace(kk, groups.size());
        if (fresh) {
            groups.emplace_back();
            // Each run is in one iteration only, so a per-iteration array for
            // each would hold a single value; with a million rows and hundreds
            // of iterations it would also take gigabytes. The same for the
            // rows keyed by themselves (no pc in an old CSV): no kind bits.
            if (kk >> 62 != 0) {
                groups.back().per_iter.assign(static_cast<size_t>(std::max(n_iter, 0)),
                                              std::numeric_limits<float>::quiet_NaN());
                groups.back().per_iter_row.assign(static_cast<size_t>(std::max(n_iter, 0)), -1);
                groups.back().per_iter_looks.assign(static_cast<size_t>(std::max(n_iter, 0)), 0.f);
            }
        }
        RankGroup& g = groups[it->second];
        g.runs++;
        const double looks = looksOf(i);
        g.looks += looks;
        const KeyDep d = tl.rows[i].dep_kind;
        g.dep_v |= d == KeyDep::Value;
        g.dep_a |= d == KeyDep::Address;
        g.dep_c |= d == KeyDep::Control;
        g.dep_tested |= tl.depTested(i);
        if (v >= threshold) g.above++;
        if (g.best_row < 0 || v > g.best) {
            g.best = v;
            g.best_row = static_cast<int>(i);
            g.peak = i < s.peak.size() ? s.peak[i] : -1;
        }
        const int k = i < iter.size() ? iter[i] : -1;
        if (k >= 0 && k < n_iter && !g.per_iter.empty()) {
            g.per_iter_looks[static_cast<size_t>(k)] += static_cast<float>(looks);
            float& p = g.per_iter[static_cast<size_t>(k)];
            if (std::isnan(p) || v > p) {
                p = v;
                g.per_iter_row[static_cast<size_t>(k)] = static_cast<int>(i);
            }
        }
    }
    const bool corrected = null && null->valid();
    std::vector<float> vals;
    for (RankGroup& g : groups) {
        if (corrected) g.sig = static_cast<float>(correctedLog10P(*null, g.best, g.looks));
        g.agg = corrected ? g.sig : g.best;
        if (n_iter < 2) continue;
        vals.clear();
        int above = 0;
        for (size_t k = 0; k < g.per_iter.size(); k++) {
            const float p = g.per_iter[k];
            if (!std::isfinite(p)) continue;
            above += p >= threshold;
            // Corrected: each iteration's max against its own looks.
            vals.push_back(corrected ? static_cast<float>(correctedLog10P(*null, p, g.per_iter_looks[k])) : p);
        }
        g.iters_run = static_cast<int>(vals.size());
        g.iters_above = above;
        // A group that ran in no iteration (code before the first call) keeps
        // its best, so it still sorts among the others.
        if (vals.empty()) continue;
        switch (agg) {
        case RankAgg::Best: break;
        case RankAgg::Median: {
            // The upper median for an even count: two iterations of 10 and 50
            // read 50, as the best would; one bad of three doesn't.
            auto mid = vals.begin() + static_cast<std::ptrdiff_t>(vals.size() / 2);
            std::nth_element(vals.begin(), mid, vals.end());
            g.agg = *mid;
            break;
        }
        case RankAgg::Worst: g.agg = *std::min_element(vals.begin(), vals.end()); break;
        }
    }
    std::stable_sort(groups.begin(), groups.end(), [](const RankGroup& a, const RankGroup& b) {
        if (a.agg != b.agg) return a.agg > b.agg;
        return a.best > b.best;
    });
    return groups;
}

LagScan scanLag(const InstrTimeline& tl, const TimelineMap& map, const float* curve, int64_t n, double raw_offset,
                const std::vector<int>& iter, int n_iter, RankBy by, float threshold, double lo, double hi,
                double step) {
    LagScan out;
    if (!curve || n <= 0 || !(step > 0) || hi < lo) return out;
    if (by == RankBy::Execution) by = RankBy::Pc;
    const int count = static_cast<int>(std::floor((hi - lo) / step + 1e-9)) + 1;
    for (int j = 0; j < count; j++) {
        LagScore ls;
        ls.lag = lo + j * step;
        const RowScores s = scoreRows(tl, map, curve, n, raw_offset, ls.lag);
        for (const RankGroup& g : rankGroups(tl, s, by, iter, n_iter, threshold)) {
            if (g.best < threshold) continue;   // nothing over it in any iteration
            ls.hits += g.iters_above;
            if (g.iters_run >= 2 && g.iters_above == g.iters_run) {
                ls.consistent++;
                if (g.dep_v || g.dep_a || g.dep_c) ls.dep_consistent++;
            }
        }
        out.lags.push_back(ls);
    }
    if (n_iter < 2) return out;
    for (int j = 0; j < static_cast<int>(out.lags.size()); j++) {
        const LagScore& c = out.lags[static_cast<size_t>(j)];
        if (c.consistent == 0) continue;
        if (out.best < 0) { out.best = j; continue; }
        const LagScore& b = out.lags[static_cast<size_t>(out.best)];
        // Ties keep the smaller lag (found first).
        const auto rank = [](const LagScore& x) { return std::make_tuple(x.dep_consistent, x.consistent, x.hits); };
        if (rank(c) > rank(b)) out.best = j;
    }
    return out;
}

int siblingRow(const InstrTimeline& tl, const std::vector<int>& iter, int row, int delta, RankBy by) {
    const int nr = static_cast<int>(std::min(tl.rows.size(), iter.size()));
    if (row < 0 || row >= nr || iter[static_cast<size_t>(row)] < 0) return -1;
    const bool have_pc = timelineHasPc(tl);
    // A run's own row is no key to step by: step by its pc instead. Function
    // and source line step by the pc too when there is one: the k-th row of
    // the function in the next iteration is another instruction as soon as
    // control flow depends on the key (an extra multiply for a 1 bit), and
    // those are the iterations this shortcut is meant to compare.
    if (by == RankBy::Execution || (have_pc && (by == RankBy::Function || by == RankBy::SourceLine)))
        by = RankBy::Pc;
    if (by == RankBy::Pc && !have_pc) return -1;
    const uint64_t kk = rankKey(tl, static_cast<size_t>(row), by, have_pc);
    const int from = iter[static_cast<size_t>(row)], to = from + delta;
    if (to < 0) return -1;
    // Rows of one iteration are contiguous, in order: count the earlier runs
    // of the same code in this iteration, then find as many in the other.
    int nth = 0;
    for (int i = row - 1; i >= 0 && iter[static_cast<size_t>(i)] == from; i--)
        if (rankKey(tl, static_cast<size_t>(i), by, have_pc) == kk) nth++;
    for (int i = 0; i < nr; i++) {
        if (iter[static_cast<size_t>(i)] != to) continue;
        if (rankKey(tl, static_cast<size_t>(i), by, have_pc) == kk && nth-- == 0) return i;
    }
    return -1;
}

// --- Checking a timeline against the setup ---

QString fileSha256(const QString& path) {
    QFile f(path);
    if (!f.open(QIODevice::ReadOnly)) return {};
    QCryptographicHash h(QCryptographicHash::Sha256);
    if (!h.addData(&f)) return {};
    return QString::fromLatin1(h.result().toHex());
}

namespace {

// An integer as the emulator reads it (Python's int(x, 0)), in decimal.
QString normInt(const QString& v) {
    bool ok = false;
    const qlonglong x = v.trimmed().toLongLong(&ok, 0);
    return ok ? QString::number(x) : v.trimmed().toLower();
}

// A --buf value as the bytes it passes, in hex: a count of fewer than six
// digits is that many zero bytes (scasim.timeline.parse_run_arguments).
QString normBuf(const QString& v) {
    const QString t = v.trimmed();
    bool digits = !t.isEmpty() && t.size() < 6;
    for (const QChar c : t) digits = digits && c.isDigit();
    return digits ? QString(2 * t.toInt(), '0') : t.toLower();
}

// --set SYMBOL=VALUE[:SIZE] by symbol, as "value:size".
std::map<QString, QString> parseSets(const QStringList& specs) {
    std::map<QString, QString> out;
    for (const QString& spec : specs) {
        const QString name = spec.section('=', 0, 0).trimmed();
        const QString rest = spec.section('=', 1);
        const QString size = rest.section(':', 1).trimmed();
        out[name] = normInt(rest.section(':', 0, 0)) + ":" + (size.isEmpty() ? QString("4") : size);
    }
    return out;
}

QString shorten(const QString& s) { return s.size() > 16 ? s.left(16) + "…" : s; }

}  // namespace

double leadInCycles(const InstrTimeline& tl) {
    const QJsonObject& m = tl.meta;
    if (m.value("window").toString() != "call") return 0;
    const double c = m.value("lead_in").toObject().value("cycles").toDouble(0);
    return std::isfinite(c) && c > 0 ? c : 0;
}

bool refillModel(const InstrTimeline& tl) {
    return tl.meta.value("cycle_flags").toObject().value("refill_on_pc_write").toBool();
}

QString axisPositionWarning(bool positions_known) {
    if (positions_known) return {};
    return "This tab doesn't say which raw sample its first point is (a resampling pipeline, joined "
           "patterns, a cut curve, or an older result), so the strip is placed as if it were sample 0. "
           "It may be shifted by the start of the analysed window.";
}

QStringList checkTimeline(const InstrTimeline& tl, const QString& elf_sha256, const QString& function,
                          const QString& args_line, const QString& window, const TimelineMap& map,
                          int64_t trace_samples, double raw_offset, const QString& target) {
    QStringList out;
    for (const auto& w : checkTimelineKinds(tl, elf_sha256, function, args_line, window, map, trace_samples,
                                            raw_offset, target))
        out << w.text;
    return out;
}

std::vector<TimelineWarning> checkTimelineKinds(const InstrTimeline& tl, const QString& elf_sha256,
                                                const QString& function, const QString& args_line,
                                                const QString& window, const TimelineMap& map,
                                                int64_t trace_samples, double raw_offset,
                                                const QString& target) {
    // Collected as texts, each tagged with its kind by the append below.
    struct Out {
        std::vector<TimelineWarning> list;
        WarningKind kind = WarningKind::Provenance;
        Out& operator<<(const QString& t) { list.push_back({t, kind}); return *this; }
    } w;
    const QJsonObject& m = tl.meta;
    if (!elf_sha256.isEmpty() && m.contains("elf_sha256") &&
        m.value("elf_sha256").toString().compare(elf_sha256, Qt::CaseInsensitive) != 0)
        w << "The timeline was made from another build of the firmware than the ELF set here.";
    if (!function.isEmpty() && m.contains("entry") && m.value("entry").toString() != function)
        w << QString("The timeline is of %1, not %2.").arg(m.value("entry").toString(), function);

    QStringList ints, bufs, sets;
    const QStringList tok = QProcess::splitCommand(args_line);
    for (qsizetype i = 0; i + 1 < tok.size(); i++) {
        if (tok[i] == "--arg") ints << normInt(tok[++i]);
        else if (tok[i] == "--buf") bufs << normBuf(tok[++i]);
        else if (tok[i] == "--set") sets << tok[++i];
    }
    if (m.contains("set")) {
        QStringList tl_sets;
        for (const auto& v : m.value("set").toArray()) tl_sets << v.toString();
        const auto a = parseSets(tl_sets), b = parseSets(sets);
        QStringList diff;
        auto shown = [](const std::map<QString, QString>& s, const QString& k) {
            const auto it = s.find(k);
            return it == s.end() ? QString("not set") : it->second.section(':', 0, 0);
        };
        std::map<QString, QString> all = a;
        all.insert(b.begin(), b.end());
        for (const auto& kv : all) {
            const QString& k = kv.first;
            const auto ia = a.find(k), ib = b.find(k);
            if (ia == a.end() || ib == b.end() || ia->second != ib->second)
                diff << QString("%1: timeline %2, here %3").arg(k, shown(a, k), shown(b, k));
        }
        if (!diff.isEmpty()) w << "Other --set values: " + diff.join("; ") + ".";
    }
    if (m.contains("args")) {
        QStringList tl_args;
        for (const auto& v : m.value("args").toArray())
            tl_args << (v.isDouble() ? QString::number(static_cast<qlonglong>(v.toDouble())) : v.toString().toLower());
        const QStringList here = ints + bufs;
        if (tl_args.size() != here.size()) {
            w << QString("The timeline was emulated with %1 arguments, %2 are set here.").arg(tl_args.size()).arg(here.size());
        } else {
            for (qsizetype i = 0; i < here.size(); i++)
                if (tl_args[i] != here[i]) {
                    w << QString("Argument %1 differs (timeline %2, here %3).")
                             .arg(i + 1).arg(shorten(tl_args[i]), shorten(here[i]));
                    break;
                }
        }
    }
    const QJsonObject replay = m.value("replay").toObject();
    if (!replay.isEmpty()) {
        const qsizetype ci = tok.indexOf("--capture"), ti = tok.indexOf("--trace");
        auto canon = [](const QString& p) {
            const QFileInfo fi(p);
            return fi.canonicalFilePath().isEmpty() ? fi.absoluteFilePath() : fi.canonicalFilePath();
        };
        const QString tl_cap = replay.value("capture").toString();
        const int tl_trace = replay.value("trace").toInt();
        if (ci >= 0 && ci + 1 < tok.size() && canon(tok[ci + 1]) != canon(tl_cap))
            w << QString("The timeline replays a trace of %1, not of %2.").arg(tl_cap, tok[ci + 1]);
        else if (ti >= 0 && ti + 1 < tok.size() && tok[ti + 1].toInt() != tl_trace)
            w << QString("The timeline replays trace %1, --trace %2 is set here.").arg(tl_trace).arg(tok[ti + 1]);
        if (replay.value("match").isBool() && !replay.value("match").toBool()) {
            w.kind = WarningKind::Replay;
            QStringList bad;
            const QJsonObject labels = replay.value("labels").toObject();
            for (auto it = labels.begin(); it != labels.end(); ++it)
                if (!it.value().toBool()) bad << it.key();
            w << QString("The replay didn't reproduce trace %1: its %2 differ from the capture's labels, so the "
                         "emulated code may not be what the device ran.").arg(tl_trace).arg(bad.join(", "));
            w.kind = WarningKind::Provenance;
        }
    }
    if (tl.hasDep()) {
        w.kind = WarningKind::Finding;
        // The first row each bit changes the control flow at: the emulator
        // stops comparing there, so there is one per bit at most.
        std::map<int, size_t> control;   // by bit number, so 9 comes before 10
        for (size_t i = 0; i < tl.rows.size(); i++) {
            if (tl.rows[i].dep_kind != KeyDep::Control) continue;
            for (const QString& t : tl.str(tl.rows[i].dep).split(' ', Qt::SkipEmptyParts))
                if (t.startsWith('c')) control.try_emplace(t.mid(1).toInt(), i);
        }
        for (const auto& [bit, row] : control)
            w << QString("Control flow depends on key bit %1 from row %2: not constant-time.").arg(bit).arg(row);
        const QJsonObject dep = m.value("dep").toObject();
        const QJsonArray bits = dep.value("bits").toArray(), patched = dep.value("patched").toArray();
        QStringList none;
        for (qsizetype k = 0; k < patched.size(); k++)
            if (patched[k].toInt() == 0)
                none << (k < bits.size() ? QString::number(bits[k].toInt()) : QString("#%1").arg(k + 1));
        if (!none.isEmpty())
            w << QString("The flip of key bit %1 found nothing in memory to patch: the dep column says nothing "
                         "about %2.").arg(none.join(", "), none.size() > 1 ? "them" : "it");
        w.kind = WarningKind::Provenance;
    }
    if (const QJsonObject cf = m.value("cycle_flags").toObject();
        !target.isEmpty() && cf.contains("refill_on_pc_write")) {
        const bool here = target.endsWith("-refill") || tok.contains("--refill");
        if (here != refillModel(tl))
            w << (refillModel(tl) ? QString("The timeline was emulated with the pipeline refill on returns, the "
                                            "target here (%1) leaves it out.").arg(target)
                                  : QString("The timeline was emulated without the pipeline refill on returns, the "
                                            "target here (%1) charges it.").arg(target));
    }
    if (m.contains("gated") && !window.isEmpty() && m.value("gated").toBool() != (window == "gate"))
        w << (m.value("gated").toBool() ? QString("The timeline was recorded with Window = gate, not %1.").arg(window)
                                        : QString("The timeline was recorded without Window = gate."));
    w.kind = WarningKind::CutShort;
    if (m.contains("instructions") && m.value("instructions").toInteger() != static_cast<qint64>(tl.rows.size()))
        w << QString("The file holds %1 of the %2 instructions it was written with: it was cut short.")
                 .arg(tl.rows.size()).arg(m.value("instructions").toInteger());
    w.kind = WarningKind::Mapping;
    if (trace_samples > 0 && !tl.rows.empty()) {
        const double end = map.sampleOf(static_cast<double>(tl.total_cycles));
        const double last = raw_offset + static_cast<double>(trace_samples);
        if (end > last)
            w << QString("The timeline runs past the end of the plot (ends at sample %1 of %2): wrong region, "
                         "iterations or clock?").arg(static_cast<qint64>(end)).arg(static_cast<qint64>(last));
        if (map.sampleOf(static_cast<double>(tl.rows.front().cycle)) < 0)
            w << "The timeline starts before sample 0: check Cycle 0 at sample.";
    }
    std::stable_sort(w.list.begin(), w.list.end(), [](const TimelineWarning& a, const TimelineWarning& b) {
        return static_cast<int>(a.kind) < static_cast<int>(b.kind);
    });
    return w.list;
}

QString replaySummary(const InstrTimeline& tl) {
    const QJsonObject r = tl.meta.value("replay").toObject();
    if (r.isEmpty()) return {};
    const QString runs = r.value("runs").toInt() > 1 ? QString(" (%1 runs)").arg(r.value("runs").toInt()) : QString();
    const QJsonValue match = r.value("match");
    if (match.isBool() && match.toBool())
        return QString("Trace %1 replayed%2: the firmware's labels match the capture's.").arg(r.value("trace").toInt()).arg(runs);
    if (match.isBool()) return QString("Trace %1 replayed%2, but its labels don't match.").arg(r.value("trace").toInt()).arg(runs);
    return QString("Trace %1 replayed%2, unchecked (the ELF records no labels).").arg(r.value("trace").toInt()).arg(runs);
}

QString timelineEmulator(const QJsonObject& meta) {
    const QJsonValue sv = meta.value("scasim");
    if (!sv.isObject()) return {};
    const QJsonObject s = sv.toObject();
    const QString named = s.value("emulator").toString();
    if (!named.isEmpty()) return named;
    return s.value("timeline_sha").toString().startsWith("native-") ? QString("native") : QString("Python");
}

namespace {
const QRegularExpression& traceOption() {
    static const QRegularExpression re(R"((?:^|\s)--trace(?:=|\s+)(\S+))");
    return re;
}
}  // namespace

int traceArg(const QString& args) {
    int trace = -1;
    auto it = traceOption().globalMatch(args);
    while (it.hasNext()) {   // the last one wins, as with argparse
        bool ok = false;
        const int n = it.next().captured(1).toInt(&ok);
        trace = ok && n >= 0 ? n : -1;
    }
    return trace;
}

QString emulatorFailureText(bool crashed, int code, const QString& errs) {
    const QString e = errs.trimmed();
    if (crashed) {
        // stderr is then empty, or only the replay's setup lines: no reason in it.
        // Only SIGKILL (the OOM killer, or Stop) points at memory; a crash is the emulator's own.
        QString msg = code == 9
            ? QString("The emulator was killed (signal 9), probably because it ran out of memory.\n\n"
                      "Emulate a smaller window: a gate, fewer iterations, or a lower --max-rows in Arguments.")
            : QString("The emulator crashed (signal %1). Check the sca-sim-trace install and Python, and run "
                      "the same command in a terminal to see why.").arg(code);
        if (!e.isEmpty()) msg += "\n\nLast output:\n" + e.right(800);
        return msg;
    }
    return "The emulator stopped with an error:\n\n" +
           (e.isEmpty() ? QString("(no error output; exit code %1)").arg(code) : e.right(1500));
}

QString withTraceArg(const QString& args, int trace) {
    QString out = args;
    out.remove(traceOption());
    out = out.trimmed();
    if (trace >= 0 && QRegularExpression(R"((?:^|\s)--capture(?:=|\s))").match(out).hasMatch())
        out += QString(" --trace %1").arg(trace);
    return out;
}

// --- Saved mappings ---

namespace {
QString captureKeyDir(const QString& capture_dir) {
    if (capture_dir.isEmpty()) return {};
    const QFileInfo cap(capture_dir);
    return cap.canonicalFilePath().isEmpty() ? cap.absoluteFilePath() : cap.canonicalFilePath();
}
}  // namespace

bool sameCaptureDir(const QString& a, const QString& b) {
    return captureKeyDir(a) == captureKeyDir(b);
}

QString mappingKey(const QString& capture_dir, const InstrTimeline& tl, const QString& csv_path) {
    const QJsonObject& m = tl.meta;
    const QString dir = captureKeyDir(capture_dir);
    const QString build = m.contains("elf_sha256") ? m.value("elf_sha256").toString()
                                                   : QFileInfo(csv_path).absoluteFilePath();
    QJsonObject what{{"capture", dir}, {"build", build}, {"entry", m.value("entry")}, {"set", m.value("set")},
                     {"args", m.value("args")}, {"cycle_model", m.value("cycle_model")},
                     {"cycles", static_cast<qint64>(tl.total_cycles)}, {"rows", static_cast<qint64>(tl.rows.size())}};
    // The cycle model's switches, only when one that every older model had off
    // is on: mappings saved for files without them (or with the historical
    // model) keep their key.
    const QJsonObject cf = m.value("cycle_flags").toObject();
    if (cf.value("refill_on_pc_write").toBool() || cf.value("skipped_cost").toDouble() != 0) what["cycle_flags"] = cf;
    return QString::fromLatin1(QCryptographicHash::hash(QJsonDocument(what).toJson(QJsonDocument::Compact),
                                                        QCryptographicHash::Sha1).toHex());
}

QJsonObject mappingToJson(const TimelineMap& map, double clock_mhz, double rate_msps, double latency_cycles,
                          double lead_cycles) {
    QJsonArray anchors;
    for (const auto& [c, s] : map.anchors) anchors.append(QJsonArray{c, s});
    return {{"origin", map.origin}, {"clock_mhz", clock_mhz}, {"rate_msps", rate_msps}, {"anchors", anchors},
            {"latency_cycles", latency_cycles}, {"lead_cycles", lead_cycles},
            {"saved", QDateTime::currentDateTimeUtc().toString(Qt::ISODateWithMs)}};
}

bool mappingFromJson(const QJsonObject& o, TimelineMap& map, double& clock_mhz, double& rate_msps, QString& err,
                     double* latency_cycles, double* lead_cycles) {
    auto number = [&o](const char* k) {
        const QJsonValue v = o.value(QLatin1String(k));
        return v.isDouble() ? v.toDouble() : std::numeric_limits<double>::quiet_NaN();
    };
    const double origin = number("origin"), clock = number("clock_mhz"), rate = number("rate_msps");
    if (!std::isfinite(origin) || !std::isfinite(clock) || !std::isfinite(rate) || clock <= 0 || rate <= 0) {
        err = "The saved mapping has no valid origin, clock or sample rate.";
        return false;
    }
    TimelineMap m;
    m.origin = origin;
    m.samples_per_cycle = rate / clock;
    for (const auto& a : o.value("anchors").toArray()) {
        const QJsonArray p = a.toArray();
        if (p.size() != 2 || !p[0].isDouble() || !p[1].isDouble() || !std::isfinite(p[0].toDouble()) ||
            !std::isfinite(p[1].toDouble())) {
            err = "The saved mapping has a broken anchor.";
            return false;
        }
        if (!m.addAnchor(p[0].toDouble(), p[1].toDouble())) {
            err = "The saved anchors put a later instruction before an earlier one.";
            return false;
        }
    }
    map = std::move(m);
    clock_mhz = clock;
    rate_msps = rate;
    if (latency_cycles) {
        const double lat = o.value("latency_cycles").toDouble(0);
        *latency_cycles = std::isfinite(lat) ? lat : 0;
    }
    if (lead_cycles) {
        const double lead = o.value("lead_cycles").toDouble(0);
        *lead_cycles = std::isfinite(lead) ? lead : 0;
    }
    return true;
}

namespace {

QJsonObject readMappings(const QString& file) {
    QFile f(file);
    if (!f.open(QIODevice::ReadOnly)) return {};
    return QJsonDocument::fromJson(f.readAll()).object();
}

}  // namespace

QJsonObject loadMapping(const QString& file, const QString& key) {
    return readMappings(file).value(key).toObject();
}

bool saveMapping(const QString& file, const QString& key, QJsonObject mapping, int keep) {
    QJsonObject all = readMappings(file);
    if (!mapping.contains("saved")) mapping["saved"] = QDateTime::currentDateTimeUtc().toString(Qt::ISODateWithMs);
    all[key] = mapping;
    if (all.size() > keep) {
        // ISO dates sort as text: drop the oldest.
        std::vector<std::pair<QString, QString>> by_date;
        for (auto it = all.begin(); it != all.end(); ++it)
            by_date.emplace_back(it.value().toObject().value("saved").toString(), it.key());
        std::sort(by_date.begin(), by_date.end());
        for (size_t i = 0; i + static_cast<size_t>(std::max(keep, 0)) < by_date.size(); i++)
            all.remove(by_date[i].second);
    }
    QDir().mkpath(QFileInfo(file).absolutePath());
    QSaveFile f(file);
    if (!f.open(QIODevice::WriteOnly)) return false;
    f.write(QJsonDocument(all).toJson(QJsonDocument::Indented));
    return f.commit();
}

// --- Fitting the iterations ---

std::vector<int64_t> callStartCycles(const InstrTimeline& tl, uint32_t fn) {
    std::vector<int64_t> out;
    std::set<int32_t> seen;
    for (const auto& r : tl.rows)
        if (r.function == fn && fn != 0 && seen.insert(r.call).second) out.push_back(r.cycle);
    return out;
}

namespace {

// Mean-removed normalised correlation of a[0, len) with b[0, len), where the
// template a has mean ma and centred norm na (0 = flat: no correlation).
double ncc(const float* a, double ma, double na, const float* b, int64_t len) {
    if (na <= 0 || len <= 0) return 0;
    double sb = 0;
    for (int64_t i = 0; i < len; i++) sb += b[i];
    const double mb = sb / static_cast<double>(len);
    double sab = 0, sbb = 0;
    for (int64_t i = 0; i < len; i++) {
        const double x = a[i] - ma, y = b[i] - mb;
        sab += x * y;
        sbb += y * y;
    }
    return sbb > 0 ? sab / (na * std::sqrt(sbb)) : 0;
}

void meanNorm(const float* a, int64_t len, double& mean, double& norm) {
    double s = 0;
    for (int64_t i = 0; i < len; i++) s += a[i];
    mean = len > 0 ? s / static_cast<double>(len) : 0;
    double ss = 0;
    for (int64_t i = 0; i < len; i++) ss += (a[i] - mean) * (a[i] - mean);
    norm = std::sqrt(ss);
}

// Head 0 placed from the fits (see fitRepeats): `rel0` is where the matches
// took it to be (the template's start), so the fits are rel0 + their offset.
void placeHead0(const TimelineMap& map, double h0, double rel0, std::vector<RepeatFit>& fits, RepeatFit& z) {
    const RepeatFit* last = nullptr;
    for (const RepeatFit& f : fits)
        if (acceptFit(f) && f.cycle > h0 && f.sample > rel0) last = &f;
    // A pin inside iteration 0 (from head 0 up to the first fitted head) fixes
    // head 0 where the map has it: the fits were predicted through that pin
    // (the running map in fitRepeats), and moving head 0 past it would leave
    // the map with a kink there, or a head-0 anchor that can't be added.
    const double h1 = fits.empty() ? std::numeric_limits<double>::infinity() : fits.front().cycle;
    bool pinned_in_0 = false;
    for (const auto& [c, s] : map.anchors)
        if (c >= h0 && c < h1) pinned_in_0 = true;
    double s0 = z.predicted;
    if (pinned_in_0) {
        s0 = map.sampleOf(h0);
    } else if (!last) {
        return;   // nothing fitted: where the map has it
    } else {
        const double rate = (last->sample - rel0) / (last->cycle - h0);
        // The last anchor before head 0 reaches it with the fitted rate. With
        // anchors but none before, the nearest one after it is reached
        // backwards instead: sampleOf no longer uses the origin once there are
        // anchors, so cycle 0 at the origin would be a place the map doesn't have.
        const std::pair<double, double>* before = nullptr;
        for (const auto& a : map.anchors)
            if (a.first < h0) before = &a;
        if (before) s0 = before->second + (h0 - before->first) * rate;
        else if (!map.anchors.empty()) s0 = map.anchors.front().second - (map.anchors.front().first - h0) * rate;
        else s0 = map.origin + h0 * rate;
    }
    const double shift = s0 - rel0;
    for (RepeatFit& f : fits)
        if (!std::isnan(f.sample)) f.sample += shift;
    z.sample = s0;
    z.ncc = z.coarse = 1;
    z.second = std::numeric_limits<double>::quiet_NaN();
}

}  // namespace

std::vector<RepeatFit> fitRepeats(const float* ref, int64_t n, double raw_offset, const TimelineMap& map,
                                  const std::vector<int64_t>& head_cycles, int64_t template_cycles,
                                  double search_frac, RepeatFit* head0) {
    std::vector<RepeatFit> out;
    if (head0) {
        *head0 = RepeatFit{};
        if (!head_cycles.empty()) {
            head0->cycle = static_cast<double>(head_cycles[0]);
            head0->predicted = head0->sample = map.sampleOf(head0->cycle);
        }
    }
    if (head_cycles.size() < 2) return out;
    for (size_t k = 1; k < head_cycles.size(); k++) {
        RepeatFit f;
        f.cycle = static_cast<double>(head_cycles[k]);
        f.predicted = map.sampleOf(f.cycle);
        out.push_back(f);
    }
    const double R = map.samples_per_cycle;
    const auto h0 = static_cast<double>(head_cycles[0]);
    const auto p0 = static_cast<int64_t>(std::llround(map.sampleOf(h0) - raw_offset));
    const auto T = static_cast<int64_t>(std::llround(map.sampleOf(h0 + static_cast<double>(template_cycles)) -
                                                     map.sampleOf(h0)));
    if (!ref || R <= 0 || T < 2 || p0 < 0 || p0 + T > n) return out;

    // Block means of d samples, in phase with the template's start.
    const int64_t d = std::max<int64_t>(1, std::llround(R / 4));
    const int64_t ph = p0 % d, nd = (n - ph) / d, td = T / d, j0 = (p0 - ph) / d;
    if (td < 2) return out;
    std::vector<float> dec(static_cast<size_t>(nd));
    for (int64_t j = 0; j < nd; j++) {
        double s = 0;
        for (int64_t i = 0; i < d; i++) s += ref[ph + j * d + i];
        dec[static_cast<size_t>(j)] = static_cast<float>(s / static_cast<double>(d));
    }
    double tm = 0, tn = 0, fm = 0, fn = 0;
    meanNorm(dec.data() + j0, td, tm, tn);
    meanNorm(ref + p0, T, fm, fn);

    // The heads are fitted one after another, each predicted from the ones
    // already found (a running map, pinned at head 0), with a window that
    // grows with its distance from the last one found rather than from head 0.
    // Grown from head 0, it covered the neighbouring iterations from about the
    // 20th on: they run the same code, match as well, and every fit there was
    // refused as not unique. The window is also kept under half the spacing
    // of the heads, for the same reason.
    int64_t spacing = std::numeric_limits<int64_t>::max();
    for (size_t k = 1; k < head_cycles.size(); k++) spacing = std::min(spacing, head_cycles[k] - head_cycles[k - 1]);
    const double cap = 0.45 * static_cast<double>(std::max<int64_t>(spacing, 1)) * R;
    TimelineMap run = map;
    run.addAnchor(h0, map.sampleOf(h0));
    double p_last = static_cast<double>(p0);
    for (RepeatFit& f : out) {
        const double pk = run.sampleOf(f.cycle) - raw_offset;
        const double half = std::min(cap, std::max(search_frac * std::fabs(pk - p_last), 20 * R));
        const int64_t lo = std::max<int64_t>(0, static_cast<int64_t>(std::floor((pk - half - static_cast<double>(ph)) / static_cast<double>(d))));
        const int64_t hi = std::min<int64_t>(nd - td, static_cast<int64_t>(std::ceil((pk + half - static_cast<double>(ph)) / static_cast<double>(d))));
        if (hi < lo) continue;   // the search window is off the curve
        std::vector<double> c(static_cast<size_t>(hi - lo + 1));
        int64_t best = lo;
        for (int64_t j = lo; j <= hi; j++) {
            c[static_cast<size_t>(j - lo)] = ncc(dec.data() + j0, tm, tn, dec.data() + j, td);
            if (c[static_cast<size_t>(j - lo)] > c[static_cast<size_t>(best - lo)]) best = j;
        }
        f.coarse = c[static_cast<size_t>(best - lo)];
        // The best match outside the main peak: the peak reaches as far as the
        // correlation keeps falling either side of it (a fixed exclusion as wide
        // as the template would leave little or nothing of the window to compare).
        int64_t pl = best, pr = best;
        while (pl > lo && c[static_cast<size_t>(pl - 1 - lo)] <= c[static_cast<size_t>(pl - lo)]) pl--;
        while (pr < hi && c[static_cast<size_t>(pr + 1 - lo)] <= c[static_cast<size_t>(pr - lo)]) pr++;
        f.second = std::numeric_limits<double>::quiet_NaN();   // nothing else to compare with
        for (int64_t j = lo; j <= hi; j++)
            if (j < pl || j > pr)
                f.second = std::isnan(f.second) ? c[static_cast<size_t>(j - lo)] : std::max(f.second, c[static_cast<size_t>(j - lo)]);
        // Full resolution, a block either side of the coarse peak.
        const int64_t s_lo = std::max<int64_t>(0, ph + best * d - 2 * d);
        const int64_t s_hi = std::min<int64_t>(n - T, ph + best * d + 2 * d);
        if (s_hi < s_lo) continue;
        double best_full = -2;
        int64_t at = ph + best * d;
        for (int64_t s = s_lo; s <= s_hi; s++) {
            const double v = ncc(ref + p0, fm, fn, ref + s, T);
            if (v > best_full) { best_full = v; at = s; }
        }
        f.ncc = std::max(best_full, 0.0);
        f.sample = static_cast<double>(at) + raw_offset;
        if (acceptFit(f) && run.addAnchor(f.cycle, f.sample)) p_last = static_cast<double>(at);
    }
    if (head0) placeHead0(map, h0, static_cast<double>(p0) + raw_offset, out, *head0);
    return out;
}

// --- Comparing timelines ---

namespace {

uint64_t mix64(uint64_t x) {   // splitmix64's finaliser: spreads every input bit
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

// FNV-1a over a string's UTF-16: stable across the two timelines' own string
// tables (their indexes differ, the text doesn't).
uint64_t textHash(const QString& s) {
    uint64_t h = 0xCBF29CE484222325ull;
    for (const QChar c : s) {
        h ^= c.unicode();
        h *= 0x100000001B3ull;
    }
    return h;
}

std::vector<uint64_t> stringHashes(const InstrTimeline& tl) {
    std::vector<uint64_t> h;
    h.reserve(tl.strings.size());
    for (const QString& s : tl.strings) h.push_back(textHash(s));
    return h;
}

// Each row's match key and its function's hash, rows [r0, r1). A new call
// (another call number) changes the hash's low bit: within one timeline that
// starts another function run, though the number itself is never compared.
void diffKeys(const InstrTimeline& tl, int r0, int r1, DiffKey key, std::vector<uint64_t>& keys,
              std::vector<uint64_t>& fns) {
    const std::vector<uint64_t> sh = stringHashes(tl);
    auto s = [&sh](uint32_t i) { return i < sh.size() ? sh[i] : 0; };
    keys.clear();
    fns.clear();
    keys.reserve(static_cast<size_t>(r1 - r0));
    fns.reserve(static_cast<size_t>(r1 - r0));
    for (int i = r0; i < r1; i++) {
        const auto& r = tl.rows[static_cast<size_t>(i)];
        const uint64_t fn = s(r.function);
        // Another function: its hash; the same one in another call: the last
        // value with the low bit flipped, so the two runs stay apart.
        const auto* prev = i > r0 ? &tl.rows[static_cast<size_t>(i) - 1] : nullptr;
        if (!prev || prev->function != r.function) fns.push_back(fn);
        else fns.push_back(prev->call != r.call ? (fns.back() ^ 1) : fns.back());
        if (key == DiffKey::Pc) {
            keys.push_back(mix64(r.pc));
        } else {
            const uint64_t where = r.line > 0 ? mix64(static_cast<uint64_t>(r.line) ^ 0x4C494E45ull) : s(r.operands);
            keys.push_back(mix64(fn ^ mix64(where ^ mix64(s(r.mnemonic)))));
        }
    }
}

// Myers' greedy diff: the matched index pairs of a[0, n) and b[0, m), in
// order, with the fewest unmatched. False (out untouched) when that takes
// more than max_d edits: the trace it keeps grows as max_d², and the time
// as (n + m)·max_d.
bool myersMatches(const uint64_t* a, int n, const uint64_t* b, int m, int max_d,
                  std::vector<std::pair<int, int>>& out) {
    max_d = std::min(max_d, n + m);
    const int off = max_d + 1;
    std::vector<int> v(static_cast<size_t>(2 * max_d + 3), 0);
    // v before step d, for diagonals k in [-d-1, d+1], at trace_at[d] + k + d + 1.
    std::vector<int> trace;
    std::vector<size_t> trace_at;
    int found = -1;
    for (int d = 0; d <= max_d && found < 0; d++) {
        trace_at.push_back(trace.size());
        trace.insert(trace.end(), v.begin() + (off - d - 1), v.begin() + (off + d + 2));
        for (int k = -d; k <= d; k += 2) {
            int x = (k == -d || (k != d && v[off + k - 1] < v[off + k + 1])) ? v[off + k + 1] : v[off + k - 1] + 1;
            int y = x - k;
            while (x < n && y < m && a[x] == b[y]) { x++; y++; }
            v[off + k] = x;
            if (x >= n && y >= m) { found = d; break; }
        }
    }
    if (found < 0) return false;
    std::vector<std::pair<int, int>> rev;
    int x = n, y = m;
    for (int d = found; d > 0; d--) {
        const int* vv = trace.data() + trace_at[d] + d + 1;   // vv[k] for k in [-d-1, d+1]
        const int k = x - y;
        const int pk = (k == -d || (k != d && vv[k - 1] < vv[k + 1])) ? k + 1 : k - 1;
        const int px = vv[pk], py = px - pk;
        while (x > px && y > py) { rev.emplace_back(x - 1, y - 1); x--; y--; }
        x = px;
        y = py;
    }
    while (x > 0 && y > 0) { rev.emplace_back(x - 1, y - 1); x--; y--; }
    out.insert(out.end(), rev.rbegin(), rev.rend());
    return true;
}

// The edit budget for sequences of n + m: about 2·10⁸ steps, and a trace of
// at most a few million ints.
int myersBudget(int64_t n_plus_m) {
    const int64_t by_time = 200'000'000 / std::max<int64_t>(n_plus_m, 1);
    return static_cast<int>(std::clamp<int64_t>(by_time, 64, 2000));
}

// Matches of rows a[a0, a1) and b[b0, b1) (indexes into the key vectors),
// appended in order. Too different to align: nothing matched, approximate set.
void matchRows(const std::vector<uint64_t>& ka, int a0, int a1, const std::vector<uint64_t>& kb, int b0, int b1,
               std::vector<std::pair<int, int>>& out, bool& approximate) {
    // The common ends first: the usual case is a long identical stream with
    // a few local differences, and this keeps Myers to the middle.
    while (a0 < a1 && b0 < b1 && ka[a0] == kb[b0]) out.emplace_back(a0++, b0++);
    std::vector<std::pair<int, int>> tail;
    while (a0 < a1 && b0 < b1 && ka[a1 - 1] == kb[b1 - 1]) tail.emplace_back(--a1, --b1);
    if (a0 < a1 && b0 < b1) {
        std::vector<std::pair<int, int>> mid;
        if (myersMatches(ka.data() + a0, a1 - a0, kb.data() + b0, b1 - b0, myersBudget(a1 - a0 + b1 - b0), mid)) {
            for (const auto& [x, y] : mid) out.emplace_back(x + a0, y + b0);
        } else {
            approximate = true;
        }
    }
    out.insert(out.end(), tail.rbegin(), tail.rend());
}

// Runs of one function (whatever its call number) in keys[r0, r1): their
// starts, and a hash of each run's whole content.
void functionRunsOf(const std::vector<uint64_t>& keys, const std::vector<uint64_t>& fns, int r0, int r1,
                    std::vector<int>& starts, std::vector<uint64_t>& hashes) {
    starts.clear();
    hashes.clear();
    for (int i = r0; i < r1;) {
        int j = i + 1;
        while (j < r1 && fns[j] == fns[i]) j++;
        uint64_t h = mix64((fns[i] & ~1ull) ^ static_cast<uint64_t>(j - i));
        for (int k = i; k < j; k++) h = mix64(h ^ keys[k]);
        starts.push_back(i);
        hashes.push_back(h);
        i = j;
    }
    starts.push_back(r1);
}

}  // namespace

DiffKey diffKeyFor(const InstrTimeline& a, const InstrTimeline& b) {
    if (!timelineHasPc(a) || !timelineHasPc(b)) return DiffKey::Code;
    if (&a == &b) return DiffKey::Pc;
    const QString sa = a.meta.value("elf_sha256").toString(), sb = b.meta.value("elf_sha256").toString();
    if (!sa.isEmpty() && !sb.isEmpty()) return sa.compare(sb, Qt::CaseInsensitive) == 0 ? DiffKey::Pc : DiffKey::Code;
    // Without both hashes: the same build if no address holds another
    // instruction in the other (a rebuild moves code, so that shows quickly).
    std::unordered_map<uint32_t, std::pair<QString, QString>> at;
    for (const auto& r : a.rows)
        if (r.pc) at.try_emplace(r.pc, a.str(r.mnemonic), a.str(r.operands));
    for (const auto& r : b.rows) {
        if (!r.pc) continue;
        const auto it = at.find(r.pc);
        if (it != at.end() && (it->second.first != b.str(r.mnemonic) || it->second.second != b.str(r.operands)))
            return DiffKey::Code;
    }
    return DiffKey::Pc;
}

TimelineDiff diffTimelineRows(const InstrTimeline& a, int a0, int a1, const InstrTimeline& b, int b0, int b1,
                              DiffKey key) {
    const int na_all = static_cast<int>(a.rows.size()), nb_all = static_cast<int>(b.rows.size());
    a0 = std::clamp(a0, 0, na_all);
    a1 = std::clamp(a1, a0, na_all);
    b0 = std::clamp(b0, 0, nb_all);
    b1 = std::clamp(b1, b0, nb_all);
    TimelineDiff d;
    d.key = key;
    std::vector<uint64_t> ka, fa, kb, fb;
    diffKeys(a, a0, a1, key, ka, fa);
    diffKeys(b, b0, b1, key, kb, fb);
    const int na = a1 - a0, nb = b1 - b0;

    // Matched rows (indexes into ka / kb). Function runs first, matched by
    // their whole content; what lies between matched runs is matched row by
    // row. One extra instruction then costs one run, not a row-level diff of
    // everything after it.
    std::vector<std::pair<int, int>> m;
    m.reserve(static_cast<size_t>(std::min(na, nb)));
    {
        int s0 = 0, t0 = 0, s1 = na, t1 = nb;
        std::vector<std::pair<int, int>> head, tail;
        while (s0 < s1 && t0 < t1 && ka[s0] == kb[t0]) head.emplace_back(s0++, t0++);
        while (s0 < s1 && t0 < t1 && ka[s1 - 1] == kb[t1 - 1]) tail.emplace_back(--s1, --t1);
        m = std::move(head);
        if (s0 < s1 && t0 < t1) {
            std::vector<int> ra, rb;
            std::vector<uint64_t> ha, hb;
            functionRunsOf(ka, fa, s0, s1, ra, ha);
            functionRunsOf(kb, fb, t0, t1, rb, hb);
            std::vector<std::pair<int, int>> runs;
            const int nra = static_cast<int>(ha.size()), nrb = static_cast<int>(hb.size());
            const bool by_runs = (nra > 1 || nrb > 1) &&
                                 myersMatches(ha.data(), nra, hb.data(), nrb, myersBudget(nra + nrb), runs);
            if (by_runs) {
                int pa = s0, pb = t0;   // where the unmatched stretch before the next matched run starts
                for (const auto& [x, y] : runs) {
                    const int len = ra[x + 1] - ra[x];
                    if (len != rb[y + 1] - rb[y] || !std::equal(ka.begin() + ra[x], ka.begin() + ra[x + 1], kb.begin() + rb[y]))
                        continue;   // a hash collision: left to the row level
                    matchRows(ka, pa, ra[x], kb, pb, rb[y], m, d.approximate);
                    for (int k = 0; k < len; k++) m.emplace_back(ra[x] + k, rb[y] + k);
                    pa = ra[x + 1];
                    pb = rb[y + 1];
                }
                matchRows(ka, pa, s1, kb, pb, t1, m, d.approximate);
            } else {
                matchRows(ka, s0, s1, kb, t0, t1, m, d.approximate);
            }
        }
        m.insert(m.end(), tail.rbegin(), tail.rend());
    }

    // The pairs, in order: between two matches, A's unmatched rows, then B's.
    d.pairs.reserve(static_cast<size_t>(na + nb) - m.size());
    int x = 0, y = 0;
    auto flush = [&](int to_x, int to_y) {
        for (; x < to_x; x++) d.pairs.push_back({a0 + x, -1, DiffOp::OnlyA});
        for (; y < to_y; y++) d.pairs.push_back({-1, b0 + y, DiffOp::OnlyB});
    };
    for (const auto& [mx, my] : m) {
        flush(mx, my);
        const bool same = a.rows[static_cast<size_t>(a0 + mx)].cycles == b.rows[static_cast<size_t>(b0 + my)].cycles;
        d.pairs.push_back({a0 + mx, b0 + my, same ? DiffOp::Same : DiffOp::Timing});
        x = mx + 1;
        y = my + 1;
    }
    flush(na, nb);

    // Counts and hunks.
    for (int i = a0; i < a1; i++) d.cycles_a += a.rows[static_cast<size_t>(i)].cycles;
    for (int i = b0; i < b1; i++) d.cycles_b += b.rows[static_cast<size_t>(i)].cycles;
    int next_a = a0, next_b = b0;   // the next row of each side not yet passed
    DiffHunk* h = nullptr;
    for (const DiffPair& p : d.pairs) {
        if (p.op == DiffOp::Same) {
            d.same++;
            h = nullptr;
        } else {
            if (!h) {
                d.hunks.push_back({next_a, next_a, next_b, next_b, 0, 0, 0, 0, 0});
                h = &d.hunks.back();
            }
            if (p.op == DiffOp::Timing) { d.timing++; h->timing++; }
            else if (p.op == DiffOp::OnlyA) { d.only_a++; h->only_a++; }
            else { d.only_b++; h->only_b++; }
            if (p.a >= 0) { h->a1 = p.a + 1; h->cycles_a += a.rows[static_cast<size_t>(p.a)].cycles; }
            if (p.b >= 0) { h->b1 = p.b + 1; h->cycles_b += b.rows[static_cast<size_t>(p.b)].cycles; }
        }
        if (p.a >= 0) next_a = p.a + 1;
        if (p.b >= 0) next_b = p.b + 1;
    }
    return d;
}

TimelineDiff diffTimelines(const InstrTimeline& a, const InstrTimeline& b) {
    return diffTimelineRows(a, 0, static_cast<int>(a.rows.size()), b, 0, static_cast<int>(b.rows.size()),
                            diffKeyFor(a, b));
}

namespace {
QString countOf(int n, const char* one, const char* many) {
    return QString("%1 %2").arg(n).arg(n == 1 ? one : many);
}
QString signedCycles(int64_t c) {
    return QString("%1%2 cycle%3").arg(c > 0 ? "+" : "").arg(c).arg(std::abs(c) == 1 ? "" : "s");
}
}  // namespace

QString diffHunkText(const DiffHunk& h, const QString& other) {
    QStringList parts;
    if (h.only_a) parts << countOf(h.only_a, "instruction", "instructions") + " not in " + other;
    if (h.only_b) parts << countOf(h.only_b, "instruction", "instructions") + " only in " + other;
    if (h.timing) parts << countOf(h.timing, "instruction", "instructions") + " with other timing";
    QString t = parts.join(", ");
    if (h.cycles_a != h.cycles_b) t += QString(" (%1 here)").arg(signedCycles(h.cycles_a - h.cycles_b));
    return t;
}

QString diffSummary(const TimelineDiff& d, const QString& other) {
    const QString how = d.key == DiffKey::Pc ? QString("matched by address")
                                             : QString("matched by function, source line and mnemonic");
    if (d.identical())
        return QString("The same %1 in the same cycles as %2 (%3).")
            .arg(countOf(d.same, "instruction", "instructions"), other, how);
    QStringList parts;
    if (d.only_a) parts << countOf(d.only_a, "instruction", "instructions") + " not in " + other;
    if (d.only_b) parts << countOf(d.only_b, "instruction", "instructions") + " only in " + other;
    if (d.timing) parts << countOf(d.timing, "instruction", "instructions") + " with other timing";
    const int64_t dc = d.cycles_a - d.cycles_b;
    const QString length = dc == 0 ? QString("Just as long as %1").arg(other)
                                   : QString("%1 cycle%2 %3 than %4")
                                         .arg(std::abs(dc))
                                         .arg(std::abs(dc) == 1 ? "" : "s")
                                         .arg(dc > 0 ? "longer" : "shorter")
                                         .arg(other);
    const int nh = static_cast<int>(d.hunks.size());
    QString t = QString("%1 %2: %3. %4 (%5).")
                    .arg(countOf(nh, "stretch", "stretches"))
                    .arg(nh == 1 ? "differs" : "differ")
                    .arg(parts.join(", "))
                    .arg(length)
                    .arg(how);
    if (d.approximate) t += " Some stretches were too different to align row by row: their counts are upper bounds.";
    return t;
}

void markDiff(const TimelineDiff& d, DiffMarks& marks) {
    int next_a = -1, pending = 0;   // B rows waiting for the next A row
    for (const DiffPair& p : d.pairs) {
        if (p.op == DiffOp::OnlyB) {
            pending++;
            continue;
        }
        if (p.a < 0 || static_cast<size_t>(p.a) >= marks.op.size()) continue;
        if (pending) { marks.gaps.emplace_back(p.a, pending); pending = 0; }
        marks.op[static_cast<size_t>(p.a)] = static_cast<uint8_t>(p.op);
        marks.other[static_cast<size_t>(p.a)] = p.b;
        next_a = p.a + 1;
    }
    if (pending) {
        // After A's last row in the range; before any of it when A had none.
        int at = next_a;
        if (at < 0) at = d.hunks.empty() ? 0 : d.hunks.back().a0;
        marks.gaps.emplace_back(at, pending);
    }
    std::sort(marks.gaps.begin(), marks.gaps.end());
}

IterationDiff diffIterations(const InstrTimeline& tl, const std::vector<int>& iter) {
    IterationDiff out;
    if (iter.size() != tl.rows.size()) return out;
    // Each iteration's rows: they are contiguous (iterationOfRows numbers them in order).
    std::vector<std::pair<int, int>> range;
    for (size_t i = 0; i < iter.size(); i++) {
        const int k = iter[i];
        if (k < 0) continue;
        if (static_cast<size_t>(k) >= range.size()) range.resize(static_cast<size_t>(k) + 1, {-1, -1});
        auto& r = range[static_cast<size_t>(k)];
        if (r.first < 0) r.first = static_cast<int>(i);
        r.second = static_cast<int>(i) + 1;
    }
    out.n_iter = static_cast<int>(range.size());
    if (out.n_iter < 2) return out;
    const DiffKey key = timelineHasPc(tl) ? DiffKey::Pc : DiffKey::Code;
    // A signature of each iteration's instructions and timing: most are equal,
    // and only those that aren't need a diff.
    std::vector<uint64_t> keys, fns;
    diffKeys(tl, 0, static_cast<int>(tl.rows.size()), key, keys, fns);
    std::vector<uint64_t> sig(range.size(), 0);
    for (size_t k = 0; k < range.size(); k++) {
        uint64_t h = mix64(static_cast<uint64_t>(range[k].second - range[k].first));
        for (int i = range[k].first; i >= 0 && i < range[k].second; i++)
            h = mix64(h ^ keys[static_cast<size_t>(i)] ^ (static_cast<uint64_t>(tl.rows[static_cast<size_t>(i)].cycles) << 1));
        sig[k] = h;
    }
    // The reference: the first iteration of the most common signature; the
    // edges only when nothing else is (two iterations, both edges).
    std::map<uint64_t, int> count;
    for (const uint64_t s : sig) count[s]++;
    int best = -1;
    for (int k = 0; k < out.n_iter; k++) {
        const bool edge = k == 0 || k == out.n_iter - 1;
        if (best < 0) { best = k; continue; }
        const bool best_edge = best == 0 || best == out.n_iter - 1;
        const int c = count[sig[static_cast<size_t>(k)]], cb = count[sig[static_cast<size_t>(best)]];
        if (c > cb || (c == cb && best_edge && !edge)) best = k;
    }
    out.ref = best;
    const auto& rr = range[static_cast<size_t>(best)];
    for (int k = 0; k < out.n_iter; k++) {
        if (sig[static_cast<size_t>(k)] == sig[static_cast<size_t>(best)] || range[static_cast<size_t>(k)].first < 0)
            continue;
        const auto& r = range[static_cast<size_t>(k)];
        IterationDiff::Item it;
        it.iter = k;
        it.diff = diffTimelineRows(tl, r.first, r.second, tl, rr.first, rr.second, key);
        if (it.diff.identical()) continue;   // a signature collision
        // An edge: one stretch, at the window's own end of the first or last
        // iteration. The window closes wherever the trigger drops, so the
        // last iteration's tail is both cut short and runs into other code.
        const auto& hs = it.diff.hunks;
        if (hs.size() == 1) {
            const bool at_start = k == 0 && hs[0].a0 == r.first && hs[0].b0 == rr.first;
            const bool at_end = k == out.n_iter - 1 && hs[0].a1 == r.second && hs[0].b1 == rr.second;
            it.edge = at_start || at_end;
        }
        if (!it.edge) (it.diff.sameCode() ? out.timing : out.control)++;
        out.differing.push_back(std::move(it));
    }
    return out;
}

QString iterationDiffSummary(const IterationDiff& d) {
    if (d.n_iter < 2) return {};
    if (d.constantTime()) {
        QString t = QString("All %1 iterations run the same instructions in the same cycles").arg(d.n_iter);
        int edges = 0;
        for (const auto& it : d.differing) edges += it.edge;
        if (edges) t += QString(" (apart from the window's %1)").arg(edges == 2 ? "start and end"
                                                                      : d.differing[0].iter == 0 ? "start" : "end");
        return t + ".";
    }
    auto list = [](const std::vector<int>& ks) {
        QStringList s;
        for (size_t i = 0; i < ks.size() && i < 8; i++) s << QString::number(ks[i]);
        if (ks.size() > 8) s << QString("… (%1 in all)").arg(ks.size());
        return s.join(", ");
    };
    std::vector<int> ctrl, tim;
    for (const auto& it : d.differing)
        if (!it.edge) (it.diff.sameCode() ? tim : ctrl).push_back(it.iter);
    QStringList parts;
    if (!ctrl.empty())
        parts << QString("iteration%1 %2 run%3 other instructions")
                     .arg(ctrl.size() == 1 ? "" : "s")
                     .arg(list(ctrl))
                     .arg(ctrl.size() == 1 ? "s" : "");
    if (!tim.empty())
        parts << QString("iteration%1 %2 take%3 a different number of cycles")
                     .arg(tim.size() == 1 ? "" : "s")
                     .arg(list(tim))
                     .arg(tim.size() == 1 ? "s" : "");
    return QString("Not constant time: compared with iteration %1, %2.").arg(d.ref).arg(parts.join("; "));
}

int findRow(const InstrTimeline& tl, const QString& query, int from, int dir) {
    const QString q = query.trimmed();
    const int n = static_cast<int>(tl.rows.size());
    if (q.isEmpty() || n == 0) return -1;
    dir = dir < 0 ? -1 : 1;
    // What the query is, decided once: an address, a source line, or text.
    bool is_pc = false;
    uint32_t pc = 0;
    {
        QString h = q;
        if (h.startsWith("0x", Qt::CaseInsensitive)) h = h.mid(2);
        else if (h.endsWith('h', Qt::CaseInsensitive)) h.chop(1);
        else h.clear();   // a bare word like "add" is hex too: only explicit addresses count
        bool ok = false;
        const qulonglong v = h.isEmpty() ? 0 : h.toULongLong(&ok, 16);
        if (ok && v <= 0xffffffffull) { is_pc = true; pc = static_cast<uint32_t>(v); }
    }
    QString file;
    int line = 0;
    if (!is_pc) {
        static const QRegularExpression re(R"(^(.*):(\d+)$)");
        if (const auto m = re.match(q); m.hasMatch()) {
            file = m.captured(1);
            line = m.captured(2).toInt();
        }
    }
    // Per string, not per row: a timeline has millions of rows and a few
    // thousand strings.
    std::vector<int8_t> hit(tl.strings.size(), -1);
    auto textHit = [&](uint32_t i) {
        if (i >= hit.size()) return false;
        if (hit[i] < 0) hit[i] = tl.strings[i].contains(q, Qt::CaseInsensitive) ? 1 : 0;
        return hit[i] == 1;
    };
    auto matches = [&](const InstrTimeline::Row& r) {
        if (is_pc) return r.pc == pc;
        if (line > 0)
            return r.line == line && (file.isEmpty() || tl.str(r.file).endsWith(file, Qt::CaseInsensitive));
        if (textHit(r.mnemonic) || textHit(r.function)) return true;
        // "ldr r3" spans the mnemonic and its operands.
        return q.contains(' ') &&
               (tl.str(r.mnemonic) + ' ' + tl.str(r.operands)).contains(q, Qt::CaseInsensitive);
    };
    int at = from < 0 || from >= n ? (dir > 0 ? -1 : n) : from;
    for (int k = 0; k < n; k++) {
        at += dir;
        if (at >= n) at = 0;
        else if (at < 0) at = n - 1;
        if (matches(tl.rows[static_cast<size_t>(at)])) return at;
    }
    return -1;
}
