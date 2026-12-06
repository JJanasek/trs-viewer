#include "instr_timeline.h"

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
#include <iterator>
#include <map>
#include <set>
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
        const QJsonObject ranges = dep.value("rows").toObject();
        for (auto it = ranges.begin(); it != ranges.end(); ++it) {
            if (unpatched.count(it.key())) continue;
            const QJsonArray a = it.value().toArray();
            if (a.size() == 2) out.dep_ranges.emplace_back(a[0].toInt(), a[1].toInt());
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
        if (out.peak[r] < 0 || v > out.score[r]) {
            out.score[r] = v;
            out.peak[r] = s + static_cast<int64_t>(std::llround(raw_offset));
        }
    }
    return out;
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
                                  const std::vector<int>& iter, int n_iter, float threshold, RankAgg agg) {
    const bool have_pc = timelineHasPc(tl);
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
            }
        }
        RankGroup& g = groups[it->second];
        g.runs++;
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
            float& p = g.per_iter[static_cast<size_t>(k)];
            if (std::isnan(p) || v > p) {
                p = v;
                g.per_iter_row[static_cast<size_t>(k)] = static_cast<int>(i);
            }
        }
    }
    std::vector<float> vals;
    for (RankGroup& g : groups) {
        g.agg = g.best;
        if (n_iter < 2) continue;
        vals.clear();
        for (const float p : g.per_iter)
            if (std::isfinite(p)) vals.push_back(p);
        g.iters_run = static_cast<int>(vals.size());
        g.iters_above = static_cast<int>(std::count_if(vals.begin(), vals.end(), [&](float p) { return p >= threshold; }));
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

int siblingRow(const InstrTimeline& tl, const std::vector<int>& iter, int row, int delta, RankBy by) {
    const int nr = static_cast<int>(std::min(tl.rows.size(), iter.size()));
    if (row < 0 || row >= nr || iter[static_cast<size_t>(row)] < 0) return -1;
    // A run's own row is no key to step by: step by its pc instead.
    if (by == RankBy::Execution) by = RankBy::Pc;
    const bool have_pc = timelineHasPc(tl);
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
    QStringList w;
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
            QStringList bad;
            const QJsonObject labels = replay.value("labels").toObject();
            for (auto it = labels.begin(); it != labels.end(); ++it)
                if (!it.value().toBool()) bad << it.key();
            w << QString("The replay didn't reproduce trace %1: its %2 differ from the capture's labels, so the "
                         "emulated code may not be what the device ran.").arg(tl_trace).arg(bad.join(", "));
        }
    }
    if (tl.hasDep()) {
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
    if (m.contains("instructions") && m.value("instructions").toInteger() != static_cast<qint64>(tl.rows.size()))
        w << QString("The file holds %1 of the %2 instructions it was written with: it was cut short.")
                 .arg(tl.rows.size()).arg(m.value("instructions").toInteger());
    if (trace_samples > 0 && !tl.rows.empty()) {
        const double end = map.sampleOf(static_cast<double>(tl.total_cycles));
        const double last = raw_offset + static_cast<double>(trace_samples);
        if (end > last)
            w << QString("The timeline runs past the end of the plot (ends at sample %1 of %2): wrong region, "
                         "iterations or clock?").arg(static_cast<qint64>(end)).arg(static_cast<qint64>(last));
        if (map.sampleOf(static_cast<double>(tl.rows.front().cycle)) < 0)
            w << "The timeline starts before sample 0: check Cycle 0 at sample.";
    }
    return w;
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

QJsonObject mappingToJson(const TimelineMap& map, double clock_mhz, double rate_msps, double latency_cycles) {
    QJsonArray anchors;
    for (const auto& [c, s] : map.anchors) anchors.append(QJsonArray{c, s});
    return {{"origin", map.origin}, {"clock_mhz", clock_mhz}, {"rate_msps", rate_msps}, {"anchors", anchors},
            {"latency_cycles", latency_cycles},
            {"saved", QDateTime::currentDateTimeUtc().toString(Qt::ISODateWithMs)}};
}

bool mappingFromJson(const QJsonObject& o, TimelineMap& map, double& clock_mhz, double& rate_msps, QString& err,
                     double* latency_cycles) {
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
    // The last anchor at or before head 0, else cycle 0 at the origin.
    double c_ref = 0, s_ref = map.origin;
    for (const auto& [c, s] : map.anchors)
        if (c <= h0) { c_ref = c; s_ref = s; }
    const RepeatFit* last = nullptr;
    for (const RepeatFit& f : fits)
        if (acceptFit(f) && f.cycle > h0 && f.sample > rel0) last = &f;
    double s0 = z.predicted;
    if (c_ref == h0) s0 = s_ref;   // pinned there
    else if (last && c_ref < h0) s0 = s_ref + (h0 - c_ref) * (last->sample - rel0) / (last->cycle - h0);
    else if (!last) return;        // nothing fitted: where the map has it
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
