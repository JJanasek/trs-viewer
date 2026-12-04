#include <gtest/gtest.h>
#include "npz.h"

#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QTemporaryDir>

#include <zlib.h>

#include <algorithm>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace {

using Entries = std::map<std::string, std::vector<uint8_t>>;

// An .npy file's bytes, the way numpy writes them.
std::vector<uint8_t> npy(const std::string& descr, const std::string& shape,
                         const void* data, size_t bytes, bool fortran = false) {
    std::string dict = "{'descr': '" + descr + "', 'fortran_order': "
                     + (fortran ? "True" : "False") + ", 'shape': " + shape + ", }";
    dict.resize(((dict.size() + 11 + 63) / 64) * 64 - 11, ' ');
    dict += '\n';
    std::vector<uint8_t> out = {0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0,
                                static_cast<uint8_t>(dict.size()), static_cast<uint8_t>(dict.size() >> 8)};
    out.insert(out.end(), dict.begin(), dict.end());
    const auto* d = static_cast<const uint8_t*>(data);
    out.insert(out.end(), d, d + bytes);
    return out;
}

template <class T>
T field(const TraceLabels& l, const std::string& name, int trace) {
    T v;
    std::memcpy(&v, l.data.data() + static_cast<size_t>(trace) * static_cast<size_t>(l.data_length)
                    + l.params.at(name).offset, sizeof v);
    return v;
}

}  // namespace

TEST(TraceLabels, EveryArrayWithARowPerTraceBecomesANamedField) {
    const uint8_t lam[3][4] = {{1, 2, 3, 4}, {5, 6, 7, 8}, {9, 10, 11, 12}};
    const int32_t retval[3] = {7, -8, 9};
    const double t_unix[3]  = {1.5, 2.5, 3.5};
    const uint8_t ok[3]     = {1, 0, 1};
    const uint8_t two[2]    = {1, 2};
    const double scalar     = 42.0;
    Entries e;
    e["lam.npy"]    = npy("|u1", "(3, 4)", lam, sizeof lam);
    e["retval.npy"] = npy("<i4", "(3,)", retval, sizeof retval);
    e["t_unix"]     = npy("<f8", "(3,)", t_unix, sizeof t_unix);
    e["ok.npy"]     = npy("|b1", "(3,)", ok, sizeof ok);
    e["two.npy"]    = npy("|u1", "(2,)", two, sizeof two);       // another length: not a label
    e["fs.npy"]     = npy("<f8", "()", &scalar, sizeof scalar);  // a scalar: not a label

    TraceLabels l;
    packTraceLabels(e, 3, {}, l);
    EXPECT_TRUE(l.unusable.empty());
    ASSERT_EQ(l.params.size(), 4u);
    EXPECT_EQ(l.data_length, 4 + 1 + 4 + 8);
    ASSERT_EQ(l.data.size(), 3u * 17u);

    const TrsTraceParam& p = l.params.at("lam");
    EXPECT_EQ(p.type, TrsParamType::BYTE);
    EXPECT_EQ(p.count, 4);
    EXPECT_EQ(p.length, 4);
    EXPECT_EQ(l.data[2u * 17u + p.offset + 3u], 12);

    EXPECT_EQ(l.params.at("retval").type, TrsParamType::INT);
    EXPECT_EQ(l.params.at("t_unix").type, TrsParamType::DOUBLE);
    EXPECT_EQ(l.params.at("ok").type, TrsParamType::BOOL);
    EXPECT_EQ(field<int32_t>(l, "retval", 1), -8);
    EXPECT_DOUBLE_EQ(field<double>(l, "t_unix", 2), 3.5);
    EXPECT_EQ(field<uint8_t>(l, "ok", 1), 0);
}

TEST(TraceLabels, MoreDimensionsAreFlattened) {
    const uint16_t a[2][2][3] = {{{1, 2, 3}, {4, 5, 6}}, {{7, 8, 9}, {10, 11, 12}}};
    Entries e;
    e["a.npy"] = npy("<u2", "(2, 2, 3)", a, sizeof a);
    TraceLabels l;
    packTraceLabels(e, 2, {}, l);
    ASSERT_EQ(l.data_length, 12);
    EXPECT_EQ(l.params.at("a").count, 6);
    EXPECT_EQ(l.params.at("a").length, 12);
    uint16_t last;
    std::memcpy(&last, l.data.data() + 12 + 10, 2);
    EXPECT_EQ(last, 12);
}

TEST(TraceLabels, TheTracesEntryIsSkipped) {
    const float traces[2][3] = {{1, 2, 3}, {4, 5, 6}};
    const uint8_t k[2] = {1, 2};
    Entries e;
    e["traces.npy"] = npy("<f4", "(2, 3)", traces, sizeof traces);
    e["k.npy"]      = npy("|u1", "(2,)", k, sizeof k);
    TraceLabels l;
    packTraceLabels(e, 2, "traces.npy", l);
    EXPECT_EQ(l.params.count("traces"), 0u);
    EXPECT_EQ(l.data_length, 1);
}

TEST(TraceLabels, AByteMatrixComesFirstWithOneBytePerElement) {
    // An older tool's plaintexts as int64: columns are data bytes 0, 1, 2.
    const int64_t textin[2][3] = {{1, 2, 300}, {4, 5, 6}};
    const uint8_t a[2] = {9, 8};      // sorts before textin
    Entries e;
    e["a.npy"]      = npy("|u1", "(2,)", a, sizeof a);
    e["textin.npy"] = npy("<i8", "(2, 3)", textin, sizeof textin);
    TraceLabels l;
    packTraceLabels(e, 2, {}, l);
    ASSERT_EQ(l.data_length, 4);
    const TrsTraceParam& t = l.params.at("textin");
    EXPECT_EQ(t.offset, 0);
    EXPECT_EQ(t.length, 3);
    EXPECT_EQ(t.type, TrsParamType::BYTE);
    EXPECT_EQ(l.params.at("a").offset, 3);
    const std::vector<uint8_t> row0(l.data.begin(), l.data.begin() + 4);
    EXPECT_EQ(row0, (std::vector<uint8_t>{1, 2, 300 & 0xFF, 9}));
}

TEST(TraceLabels, AFloatByteMatrixIsConverted) {
    const float data[2][2] = {{1.0f, 255.0f}, {3.0f, 256.0f}};
    Entries e;
    e["data.npy"] = npy("<f4", "(2, 2)", data, sizeof data);
    TraceLabels l;
    packTraceLabels(e, 2, {}, l);
    EXPECT_EQ(l.data, (std::vector<uint8_t>{1, 255, 3, 0}));
}

TEST(TraceLabels, WhatCantBeUsedIsNamed) {
    const char32_t names[2][4] = {};
    const uint8_t f_order[2][2] = {{1, 2}, {3, 4}};
    const int32_t big[2] = {1, 2};
    const std::vector<uint8_t> too_long(2u * 40000u, 7);
    const uint8_t good[2] = {1, 2};
    Entries e;
    e["names.npy"]    = npy("<U4", "(2,)", names, sizeof names);
    e["f_order.npy"]  = npy("|u1", "(2, 2)", f_order, sizeof f_order, /*fortran=*/true);
    e["big.npy"]      = npy(">i4", "(2,)", big, sizeof big);
    e["too_long.npy"] = npy("|u1", "(2, 40000)", too_long.data(), too_long.size());
    e["good.npy"]     = npy("|u1", "(2,)", good, sizeof good);
    e["other.npy"]    = npy("<U4", "(5,)", names, sizeof names);   // not per trace: not mentioned
    TraceLabels l;
    packTraceLabels(e, 2, {}, l);
    EXPECT_EQ(l.params.size(), 1u);
    EXPECT_EQ(l.data_length, 1);
    std::sort(l.unusable.begin(), l.unusable.end());
    EXPECT_EQ(l.unusable, (std::vector<std::string>{"big", "f_order", "names", "too_long"}));
}

TEST(TraceLabels, ACutOffArrayIsNotRead) {
    const uint8_t only_one[1] = {1};
    Entries e;
    e["short.npy"] = npy("|u1", "(1000,)", only_one, sizeof only_one);
    TraceLabels l;
    packTraceLabels(e, 1000, {}, l);
    EXPECT_TRUE(l.params.empty());
    EXPECT_EQ(l.data_length, 0);
    EXPECT_EQ(l.unusable, std::vector<std::string>{"short"});
}

TEST(Npz, SavedArchiveReadsBack) {
    QTemporaryDir dir;
    const QString path = dir.filePath("a.npz");
    const std::vector<uint8_t> a = {1, 2, 3}, b(1000, 9);
    QString err;
    ASSERT_TRUE(saveNpz(path, {{"a.npy", a}, {"b.npy", b}}, err)) << err.toStdString();
    Entries e;
    ASSERT_TRUE(loadNpz(path, e, err)) << err.toStdString();
    EXPECT_EQ(e.at("a.npy"), a);
    EXPECT_EQ(e.at("b.npy"), b);
}

// A corrupt archive's sizes are checked against the file before anything
// is allocated or read: an error, not a 4 GB allocation or garbage.
TEST(Npz, CorruptSizesAreRefused) {
    QTemporaryDir dir;
    const QString path = dir.filePath("a.npz");
    QString err;
    ASSERT_TRUE(saveNpz(path, {{"a.npy", std::vector<uint8_t>(100, 7)}}, err)) << err.toStdString();
    QFile f(path);
    ASSERT_TRUE(f.open(QIODevice::ReadOnly));
    const QByteArray good = f.readAll();
    f.close();
    const int eocd = good.size() - 22;
    const auto u32 = [](const QByteArray& b, int at) {
        return uint32_t(uint8_t(b[at])) | uint32_t(uint8_t(b[at + 1])) << 8
             | uint32_t(uint8_t(b[at + 2])) << 16 | uint32_t(uint8_t(b[at + 3])) << 24;
    };
    const int cd = static_cast<int>(u32(good, eocd + 16));
    auto writeVariant = [&](const QByteArray& bytes) {
        QFile w(path);
        EXPECT_TRUE(w.open(QIODevice::WriteOnly | QIODevice::Truncate));
        w.write(bytes);
    };
    Entries e;
    // The entry claims 0xF0000000 bytes.
    QByteArray huge = good;
    for (int k : {20, 24}) {
        huge[cd + k] = 0; huge[cd + k + 1] = 0; huge[cd + k + 2] = 0; huge[cd + k + 3] = char(0xF0);
    }
    writeVariant(huge);
    EXPECT_FALSE(loadNpz(path, e, err));
    EXPECT_TRUE(err.contains("corrupt")) << err.toStdString();
    // The central directory claims to be larger than the file.
    QByteArray big_cd = good;
    big_cd[eocd + 14] = char(0x7F);
    writeVariant(big_cd);
    EXPECT_FALSE(loadNpz(path, e, err));
    EXPECT_TRUE(err.contains("corrupt")) << err.toStdString();
}

TEST(Npz, LabelsNextToAMatrix) {
    QTemporaryDir dir;
    const QString npy_path = dir.filePath("traces.npy");
    auto touch = [&](const char* name) {
        QFile f(dir.filePath(name));
        ASSERT_TRUE(f.open(QIODevice::WriteOnly));
    };
    EXPECT_TRUE(findLabelsNextTo(npy_path).isEmpty());
    touch("unrelated.npz");
    EXPECT_TRUE(findLabelsNextTo(npy_path).isEmpty());
    touch("labels.npz");
    EXPECT_EQ(findLabelsNextTo(npy_path), dir.filePath("labels.npz"));
    touch("traces.npz");
    EXPECT_EQ(findLabelsNextTo(npy_path), dir.filePath("traces.npz"));
    touch("traces_labels.npz");
    EXPECT_EQ(findLabelsNextTo(npy_path), dir.filePath("traces_labels.npz"));
}

// ---------------------------------------------------------------------------
// Captures: <folder>/traces.npy with labels.npz next to it, alone or as one set
// ---------------------------------------------------------------------------

namespace {
// 3 traces of 2 int16 samples, starting at `base`; lam = base + trace, per byte.
void writeCapture(const QDir& dir, int16_t base, bool with_labels = true) {
    ASSERT_TRUE(QDir().mkpath(dir.path()));
    const int16_t x[3][2] = {{base, int16_t(base + 1)}, {int16_t(base + 2), int16_t(base + 3)},
                             {int16_t(base + 4), int16_t(base + 5)}};
    const auto bytes = npy("<i2", "(3, 2)", x, sizeof x);
    QFile f(dir.filePath("traces.npy"));
    ASSERT_TRUE(f.open(QIODevice::WriteOnly));
    f.write(reinterpret_cast<const char*>(bytes.data()), static_cast<qint64>(bytes.size()));
    f.close();
    if (!with_labels) return;
    uint8_t lam[3][2];
    for (int t = 0; t < 3; t++) lam[t][0] = lam[t][1] = static_cast<uint8_t>(base + t);
    QString err;
    ASSERT_TRUE(saveNpz(dir.filePath("labels.npz"), {{"lam.npy", npy("|u1", "(3, 2)", lam, sizeof lam)}}, err));
}
}  // namespace

TEST(Captures, OneOpensWithItsLabels) {
    QTemporaryDir tmp;
    const QDir dir(tmp.filePath("run"));
    writeCapture(dir, 10);
    TrsFile f;
    std::string err;
    ASSERT_TRUE(openTraceFile(f, dir.filePath("traces.npy").toStdString(), err)) << err;
    EXPECT_TRUE(f.dataInMemory());
    EXPECT_EQ(f.readData(2), (std::vector<uint8_t>{12, 12}));
    EXPECT_FLOAT_EQ(f.readSample(1, 1), 13.0f);
}

TEST(Captures, SeveralAreOneSetWithEachOnesLabels) {
    QTemporaryDir tmp;
    const QDir a(tmp.filePath("run_a")), b(tmp.filePath("run_b"));
    writeCapture(a, 10);
    writeCapture(b, 20);
    TrsFile f;
    std::string err;
    ASSERT_TRUE(f.openCombined({a.filePath("traces.npy").toStdString(), b.filePath("traces.npy").toStdString()},
                               err, {}, &openTraceFile)) << err;
    EXPECT_EQ(f.header().num_traces, 6);
    EXPECT_EQ(f.header().data_length, 2);
    EXPECT_EQ(f.header().param_map.count("lam"), 1u);
    EXPECT_TRUE(f.dataInMemory());
    EXPECT_EQ(f.readData(2), (std::vector<uint8_t>{12, 12}));
    EXPECT_EQ(f.readData(3), (std::vector<uint8_t>{20, 20}));
    EXPECT_FLOAT_EQ(f.readSample(5, 0), 24.0f);
    EXPECT_EQ(f.parts().at(1).first_trace, 3);
    EXPECT_TRUE(f.openNotes().empty());
}

TEST(Captures, OneWithoutLabelsDoesntFitTheOthers) {
    QTemporaryDir tmp;
    const QDir a(tmp.filePath("run_a")), b(tmp.filePath("run_b"));
    writeCapture(a, 10);
    writeCapture(b, 20, /*with_labels=*/false);
    TrsFile f;
    std::string err;
    EXPECT_FALSE(f.openCombined({a.filePath("traces.npy").toStdString(), b.filePath("traces.npy").toStdString()},
                                err, {}, &openTraceFile));
    EXPECT_NE(err.find("run_b/traces.npy"), std::string::npos) << err;
    EXPECT_NE(err.find("data bytes"), std::string::npos) << err;
}

TEST(Captures, AnNpzIsOneToo) {
    QTemporaryDir tmp;
    const float x[3][2] = {{1, 2}, {3, 4}, {5, 6}};
    const uint8_t k[3] = {7, 8, 9};
    QString qerr;
    ASSERT_TRUE(saveNpz(tmp.filePath("a.npz"), {{"traces.npy", npy("<f4", "(3, 2)", x, sizeof x)},
                                                {"k.npy", npy("|u1", "(3,)", k, sizeof k)}}, qerr));
    TrsFile f;
    std::string err;
    ASSERT_TRUE(openTraceFile(f, tmp.filePath("a.npz").toStdString(), err)) << err;
    EXPECT_FLOAT_EQ(f.readSample(2, 1), 6.0f);
    EXPECT_EQ(f.readData(1), std::vector<uint8_t>{8});
    EXPECT_EQ(f.header().param_map.count("k"), 1u);

    TrsFile none;
    QFile bad(tmp.filePath("b.npz"));
    ASSERT_TRUE(saveNpz(bad.fileName(), {{"k.npy", npy("|u1", "(3,)", k, sizeof k)}}, qerr));
    EXPECT_FALSE(openTraceFile(none, bad.fileName().toStdString(), err));
}

TEST(Captures, TheFilesOfAFolder) {
    QTemporaryDir tmp;
    QDir root(tmp.path());
    auto touch = [&](const QString& rel) {
        ASSERT_TRUE(QDir().mkpath(QFileInfo(root.filePath(rel)).absolutePath()));
        QFile f(root.filePath(rel));
        ASSERT_TRUE(f.open(QIODevice::WriteOnly));
    };
    touch("run_1/traces.npy");
    touch("run_1/labels.npz");
    touch("run_1/meta.json");
    touch("run_2/traces.npz");
    touch("notes/readme.txt");
    EXPECT_EQ(traceFilesInFolder(root.filePath("run_1")), QStringList{root.filePath("run_1/traces.npy")});
    EXPECT_EQ(traceFilesInFolder(tmp.path()),
              (QStringList{root.filePath("run_1/traces.npy"), root.filePath("run_2/traces.npz")}));
    EXPECT_TRUE(traceFilesInFolder(root.filePath("notes")).isEmpty());

    touch("parts/a_0.trs");
    touch("parts/a_1.trs");
    touch("parts/b.npy");
    touch("parts/b.npz");          // b.npy's labels
    touch("parts/c_labels.npz");
    touch("parts/d.npz");
    EXPECT_EQ(traceFilesInFolder(root.filePath("parts")),
              (QStringList{root.filePath("parts/a_0.trs"), root.filePath("parts/a_1.trs"),
                           root.filePath("parts/b.npy"), root.filePath("parts/d.npz")}));
}

TEST(Captures, NamesKeepTheirFolder) {
    EXPECT_EQ(traceFileName("/x/run_1/traces.npy"), "run_1/traces.npy");
    EXPECT_EQ(traceFileName("/x/run_1/a.npz"), "run_1/a.npz");
    EXPECT_EQ(traceFileName("/x/run_1/a.trs"), "a.trs");
    EXPECT_EQ(traceFileName("traces.npy"), "traces.npy");
}

// Unsigned values read as unsigned, whatever their width.
TEST(Npy, UnsignedElementsKeepTheirValue) {
    const uint8_t  u1[] = {200, 255};
    const uint16_t u2[] = {40000, 65535};
    const uint32_t u4[] = {3000000000u, 1};
    const int8_t   i1[] = {-56, 5};
    NpyArray a;
    QString err;
    ASSERT_TRUE(parseNpyArray(npy("|u1", "(2,)", u1, sizeof u1), a, err)) << err.toStdString();
    EXPECT_EQ(npyElementAsInt64(a, 0), 200);
    EXPECT_EQ(npyElementAsDouble(a, 1), 255.0);
    ASSERT_TRUE(parseNpyArray(npy("<u2", "(2,)", u2, sizeof u2), a, err));
    EXPECT_EQ(npyElementAsInt64(a, 0), 40000);
    ASSERT_TRUE(parseNpyArray(npy("<u4", "(2,)", u4, sizeof u4), a, err));
    EXPECT_EQ(npyElementAsInt64(a, 0), 3000000000LL);
    ASSERT_TRUE(parseNpyArray(npy("|i1", "(2,)", i1, sizeof i1), a, err));
    EXPECT_EQ(npyElementAsInt64(a, 0), -56);
    EXPECT_EQ(npyElementCount(a), 2);
}

// A payload shorter than the shape is refused, not read past its end.
TEST(Npy, ATruncatedPayloadIsRefused) {
    const float v[] = {1, 2, 3};
    NpyArray a;
    QString err;
    EXPECT_FALSE(parseNpyArray(npy("<f4", "(2, 2)", v, sizeof v), a, err));
    EXPECT_TRUE(parseNpyArray(npy("<f4", "(3,)", v, sizeof v), a, err)) << err.toStdString();
}

// buildNpy() writes what numpy writes, and parseNpyHeader() reads both back.
TEST(Npy, TheBuilderMatchesNumpyAndParsesBack) {
    const int16_t x[6] = {1, -2, 3, -4, 5, -6};
    EXPECT_EQ(buildNpy("<i2", {2, 3}, x, sizeof x), npy("<i2", "(2, 3)", x, sizeof x));
    EXPECT_EQ(buildNpy("<i2", {6}, x, sizeof x), npy("<i2", "(6,)", x, sizeof x));

    for (const std::vector<int64_t>& shape : {std::vector<int64_t>{}, {6}, {2, 3}, {1, 2, 3}}) {
        const auto b = buildNpy("<i2", shape, x, sizeof x);
        NpyHeader h;
        std::string err;
        ASSERT_TRUE(parseNpyHeader(b.data(), b.size(), h, err)) << err;
        EXPECT_EQ(h.shape, shape);
        EXPECT_EQ(h.descr, "<i2");
        EXPECT_EQ(h.elem_size, 2);
        EXPECT_FALSE(h.is_unsigned);
        EXPECT_FALSE(h.fortran_order);
        EXPECT_EQ(h.data_offset % 64, 0u);
        EXPECT_EQ(b.size() - h.data_offset, sizeof x);
        EXPECT_EQ(npyValueAsInt64(h, b.data() + h.data_offset + 2), -2);
    }
}

// A shape too long for a 64 KiB header takes format 2.0.
TEST(Npy, AHugeHeaderTakesVersionTwo) {
    const std::vector<int64_t> shape(30000, 1);   // "1, " × 30000: ~90 KB
    const float v = 7.0f;
    const auto b = buildNpy("<f4", shape, &v, sizeof v);
    EXPECT_EQ(b[6], 2);
    NpyHeader h;
    std::string err;
    ASSERT_TRUE(parseNpyHeader(b.data(), b.size(), h, err)) << err;
    EXPECT_EQ(h.shape.size(), shape.size());
    EXPECT_EQ(npyValueAsDouble(h, b.data() + h.data_offset), 7.0);
}

TEST(Npy, WhatIsntAnArrayIsRefused) {
    NpyHeader h;
    std::string err;
    const std::vector<uint8_t> junk(20, 'x');
    EXPECT_FALSE(parseNpyHeader(junk.data(), junk.size(), h, err));
    auto b = buildNpy("<f4", {3}, nullptr, 0);
    EXPECT_FALSE(parseNpyHeader(b.data(), 20, h, err));          // header cut off
    const auto other = npy(">f4", "(2,)", nullptr, 0);           // big-endian: read, not supported
    ASSERT_TRUE(parseNpyHeader(other.data(), other.size(), h, err));
    EXPECT_FALSE(npySupported(h));
    EXPECT_EQ(h.shape, (std::vector<int64_t>{2}));
    const auto neg = npy("<f4", "(-2,)", nullptr, 0);
    EXPECT_FALSE(parseNpyHeader(neg.data(), neg.size(), h, err));
    const float f[4] = {};
    const auto fort = npy("<f4", "(2, 2)", f, sizeof f, true);
    ASSERT_TRUE(parseNpyHeader(fort.data(), fort.size(), h, err));
    EXPECT_TRUE(h.fortran_order);
    std::vector<float> data;
    std::vector<int64_t> shape;
    QString qerr;
    EXPECT_FALSE(parseNpyBytes(fort, data, shape, qerr));       // would read transposed
}

// Every supported dtype reads as floats; saveNpy() writes what loadNpyFile() reads.
TEST(Npy, AnyDtypeReadsAsFloatsAndAFileRoundTrips) {
    const uint16_t u[3] = {1, 40000, 65535};
    const double d[3] = {0.5, -1.25, 1e6};
    std::vector<float> data;
    std::vector<int64_t> shape;
    QString err;
    ASSERT_TRUE(parseNpyBytes(buildNpy("<u2", {3}, u, sizeof u), data, shape, err)) << err.toStdString();
    EXPECT_EQ(data, (std::vector<float>{1, 40000, 65535}));
    ASSERT_TRUE(parseNpyBytes(buildNpy("<f8", {3, 1}, d, sizeof d), data, shape, err)) << err.toStdString();
    EXPECT_EQ(data, (std::vector<float>{0.5f, -1.25f, 1e6f}));
    EXPECT_EQ(shape, (std::vector<int64_t>{3, 1}));
    EXPECT_FALSE(parseNpyBytes(buildNpy("<f4", {}, d, 4), data, shape, err));   // a scalar

    QTemporaryDir dir;
    const QString path = dir.filePath("curve.npy");
    const std::vector<float> curve = {1.5f, -2.0f, 3.25f, 0.0f};
    ASSERT_TRUE(saveNpy(path, curve, err)) << err.toStdString();
    ASSERT_TRUE(loadNpyFile(path, data, shape, err)) << err.toStdString();
    EXPECT_EQ(data, curve);
    EXPECT_EQ(shape, (std::vector<int64_t>{4}));
    // A file that can't be written leaves no file.
    EXPECT_FALSE(saveNpy(dir.filePath("no/such/dir/x.npy"), curve, err));
    EXPECT_FALSE(loadNpyFile(dir.filePath("missing.npy"), data, shape, err));
}

// TrsFile reads an .npy with the same header parser: an int8 matrix.
TEST(Npy, ATraceMatrixOpensThroughTheSameParser) {
    QTemporaryDir dir;
    const int8_t x[6] = {-1, 2, -3, 4, -5, 6};
    QString err;
    ASSERT_TRUE(saveNpy(dir.filePath("t.npy"), "|i1", {2, 3}, x, sizeof x, err));
    TrsFile f;
    std::string e;
    ASSERT_TRUE(f.openNpy(dir.filePath("t.npy").toStdString(), e)) << e;
    EXPECT_EQ(f.header().num_traces, 2);
    EXPECT_EQ(f.header().num_samples, 3);
    float row[3];
    ASSERT_GT(f.readSamples(1, 0, 3, row), 0);
    EXPECT_EQ(row[0], 4.0f);
    EXPECT_EQ(row[2], 6.0f);
    ASSERT_TRUE(saveNpy(dir.filePath("u.npy"), "<u2", {2, 3}, x, sizeof x, err));
    EXPECT_FALSE(f.openNpy(dir.filePath("u.npy").toStdString(), e));   // not a TRS sample coding
}

TEST(NpzStream, StreamedEntriesReadBackAsWritten) {
    QTemporaryDir dir;
    ASSERT_TRUE(dir.isValid());
    const QString path = dir.filePath("s.npz");
    std::vector<uint8_t> a(100000), b{1, 2, 3};
    for (size_t i = 0; i < a.size(); i++) a[i] = static_cast<uint8_t>(i * 7);
    QString err;
    NpzStream z(path);
    ASSERT_TRUE(z.open(err)) << err.toStdString();
    ASSERT_TRUE(z.beginEntry("a.bin", a.size(), err)) << err.toStdString();
    for (size_t at = 0; at < a.size(); at += 333)   // in pieces, as an export writes it
        ASSERT_TRUE(z.append(a.data() + at, std::min<size_t>(333, a.size() - at), err)) << err.toStdString();
    ASSERT_TRUE(z.endEntry(err)) << err.toStdString();
    ASSERT_TRUE(z.beginEntry("b.bin", b.size(), err) && z.append(b.data(), b.size(), err) && z.endEntry(err));
    ASSERT_TRUE(z.commit(err)) << err.toStdString();

    std::map<std::string, std::vector<uint8_t>> back;
    ASSERT_TRUE(loadNpz(path, back, err)) << err.toStdString();
    EXPECT_EQ(back["a.bin"], a);
    EXPECT_EQ(back["b.bin"], b);
    // The CRC patched into the first local header (14 bytes in) is the data's.
    QFile f(path);
    ASSERT_TRUE(f.open(QIODevice::ReadOnly));
    const QByteArray head = f.read(18);
    uint32_t crc = 0;
    std::memcpy(&crc, head.constData() + 14, 4);
    EXPECT_EQ(crc, static_cast<uint32_t>(::crc32(::crc32(0L, Z_NULL, 0), a.data(), static_cast<uInt>(a.size()))));
}

TEST(NpzStream, AnEntryMustGetTheBytesItWasDeclaredWith) {
    QTemporaryDir dir;
    ASSERT_TRUE(dir.isValid());
    QString err;
    {
        NpzStream z(dir.filePath("short.npz"));
        ASSERT_TRUE(z.open(err) && z.beginEntry("x", 10, err) && z.append("abc", 3, err));
        EXPECT_FALSE(z.endEntry(err));
        EXPECT_FALSE(z.append("0123456789", 10, err)) << "past the declared size";
    }
    // Never committed: nothing is left behind.
    EXPECT_FALSE(QFileInfo::exists(dir.filePath("short.npz")));
    EXPECT_FALSE(NpzStream::fits({{"traces.npy", uint64_t{5} << 30}}, err));
    EXPECT_TRUE(NpzStream::fits({{"traces.npy", uint64_t{1} << 30}}, err));
}
