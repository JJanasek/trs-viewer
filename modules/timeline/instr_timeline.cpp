#include "instr_timeline.h"

#include "npz.h"

#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QHash>
#include <QJsonDocument>
#include <QStringList>

#include <algorithm>
#include <cmath>
#include <iterator>
#include <map>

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

    enum Col { Cycle, Cycles, Pc, Mnemonic, Operands, Function, Call, File, Line, NCols };
    static const char* kNames[NCols] = {"cycle", "cycles", "pc", "mnemonic", "operands",
                                        "function", "call", "file", "line"};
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
        out.rows.push_back(r);
    }
    if (!have_header || out.rows.empty()) {
        err = QString("%1 holds no instructions.").arg(path);
        return false;
    }
    out.total_cycles = out.rows.back().cycle + out.rows.back().cycles;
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

bool readCaptureSetup(const QString& path, CaptureSetup& out, QString& err) {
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
    out.function = "crypto_scalarmult_curve25519";
    out.window = "gate";
    out.platform = meta.value("platform").toString();
    if (meta.contains("presamples")) out.origin = meta.value("presamples").toDouble();
    if (meta.value("sample_rate").toDouble() > 0) out.rate_msps = meta.value("sample_rate").toDouble() / 1e6;

    const QString point = firstPointHex(dir.filePath("labels.npz"));
    QStringList args{"--buf", "32", "--buf", point.isEmpty() ? QString("32") : point,
                     "--set", QString("g_sca_trig_region=%1:1").arg(region)};
    QString iters;
    if (meta.contains("iter_first")) {
        const int first = meta.value("iter_first").toInt();
        const int last = meta.value("iter_last").toInt(first);
        args << "--set" << QString("g_sca_trig_first=%1:2").arg(first)
             << "--set" << QString("g_sca_trig_last=%1:2").arg(last);
        iters = QString(", iterations %1 to %2").arg(first).arg(last);
    }
    out.args = args.join(' ');
    out.hex = findHex(dir, meta, out.platform, out.hex_note);
    out.summary = QString("Capture: %1%2%3, trigger at sample %4.")
                      .arg(meta.value("region").toString(), iters,
                           point.isEmpty() ? QString(", no point in labels.npz (zero point used)")
                                           : QString(", trace 0's point"))
                      .arg(std::isnan(out.origin) ? QString("?") : QString::number(out.origin));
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
