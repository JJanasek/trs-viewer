#include <gtest/gtest.h>
#include "align.h"
#include "file_format.h"
#include "npz.h"
#include "processing.h"
#include "transform_registry.h"

#include <QDir>
#include <QFile>
#include <QTemporaryDir>

#include <cmath>
#include <vector>

// The file format registry, the generic export loop, and a module's format
// (modules/csv) written and read back.

namespace {

// 4 traces of 6 samples: trace t, sample s = 10 t + s.
void makeSet(TrsFile& f) {
    std::vector<float> m;
    for (int t = 0; t < 4; t++)
        for (int s = 0; s < 6; s++) m.push_back(static_cast<float>(10 * t + s));
    ASSERT_TRUE(f.openFromArray(m.data(), 4, 6));
}

std::vector<float> row(const TrsFile& f, int trace) {
    std::vector<float> r(static_cast<size_t>(f.header().num_samples));
    f.readSamples(trace, 0, f.header().num_samples, r.data());
    return r;
}

}  // namespace

TEST(FileFormat, RegistryRefusesWhatItCannotUse) {
    auto& reg = FileFormatRegistry::instance();
    FileFormatInfo f;
    f.id = "test_refused";
    f.extensions = {"refused"};
    EXPECT_FALSE(reg.add(f)) << "neither open nor create";
    f.open = [](TrsFile&, const std::string&, std::string&) { return false; };
    f.extensions = {"trs"};
    EXPECT_FALSE(reg.add(f)) << "a built-in extension";
    f.extensions = {"csv"};
    EXPECT_FALSE(reg.add(f)) << "an extension another format has";
    f.extensions = {};
    EXPECT_FALSE(reg.add(f)) << "no extension";
    f.id = "csv";
    f.extensions = {"refused"};
    EXPECT_FALSE(reg.add(f)) << "an id that is taken";
    EXPECT_EQ(reg.find("test_refused"), nullptr);
}

TEST(FileFormat, CsvIsRegisteredAndFoundByExtension) {
    const auto& reg = FileFormatRegistry::instance();
    const FileFormatInfo* csv = reg.find("csv");
    ASSERT_NE(csv, nullptr);
    EXPECT_TRUE(csv->open);
    EXPECT_TRUE(csv->create);
    EXPECT_EQ(reg.forPath("/some/where/Traces.CSV"), csv);
    EXPECT_EQ(reg.forPath("/some/where/traces.trs"), nullptr);
    EXPECT_EQ(reg.forPath("/some/where/traces"), nullptr);
    EXPECT_TRUE(reg.openPatterns().contains("*.csv"));
}

TEST(FileFormat, ExportAndOpenAgain) {
    QTemporaryDir dir;
    ASSERT_TRUE(dir.isValid());
    const QString path = dir.filePath("out.csv");
    TrsFile src;
    makeSet(src);

    TraceExportRange range;
    range.first_trace = 1;
    range.count = 3;
    QString err;
    int32_t written = 0;
    int calls = 0;
    ASSERT_TRUE(exportTracesWith(*FileFormatRegistry::instance().find("csv"), path, &src, range, {},
                                 [&](int32_t, int32_t total) { calls++; return total == 3; }, err, &written))
        << err.toStdString();
    EXPECT_EQ(written, 3);
    EXPECT_GE(calls, 3);

    // Through the opener everything uses (File › Open, combined sets).
    TrsFile back;
    std::string oerr;
    ASSERT_TRUE(openTraceFile(back, path.toStdString(), oerr)) << oerr;
    EXPECT_EQ(back.header().num_traces, 3);
    EXPECT_EQ(back.header().num_samples, 6);
    for (int t = 0; t < 3; t++) EXPECT_EQ(row(back, t), row(src, t + 1));
}

TEST(FileFormat, ExportAppliesWindowShiftsAndPipeline) {
    QTemporaryDir dir;
    ASSERT_TRUE(dir.isValid());
    const QString path = dir.filePath("out.csv");
    TrsFile src;
    makeSet(src);

    TraceExportRange range;
    range.first_trace = 0;
    range.count = 4;
    range.first_sample = 1;
    range.num_samples = 3;
    range.read_lo = 0;                 // a shifted read may use the whole trace
    range.read_hi = 6;
    range.shifts_first_trace = 1;      // trace 0: outside the alignment, left out
    range.shifts = {0, 2, kAlignDiscardShift};   // trace 3: discarded
    const auto negate = TransformRegistry::instance().make("negate", {});
    ASSERT_TRUE(negate);
    QString err;
    int32_t written = 0;
    ASSERT_TRUE(exportTracesWith(*FileFormatRegistry::instance().find("csv"), path, &src, range, {negate},
                                 nullptr, err, &written)) << err.toStdString();
    EXPECT_EQ(written, 2);

    TrsFile back;
    std::string oerr;
    ASSERT_TRUE(openTraceFile(back, path.toStdString(), oerr)) << oerr;
    ASSERT_EQ(back.header().num_traces, 2);
    ASSERT_EQ(back.header().num_samples, 3);
    EXPECT_EQ(row(back, 0), (std::vector<float>{-11, -12, -13}));   // trace 1, shift 0
    EXPECT_EQ(row(back, 1), (std::vector<float>{-23, -24, -25}));   // trace 2, shift 2
}

TEST(FileFormat, ExportStopsWhenCancelledOrEmpty) {
    QTemporaryDir dir;
    ASSERT_TRUE(dir.isValid());
    TrsFile src;
    makeSet(src);
    const FileFormatInfo& csv = *FileFormatRegistry::instance().find("csv");
    TraceExportRange range;
    range.count = 4;
    QString err;
    EXPECT_FALSE(exportTracesWith(csv, dir.filePath("a.csv"), &src, range, {},
                                  [](int32_t done, int32_t) { return done < 1; }, err));
    EXPECT_EQ(err, "Export cancelled.");

    // A cancelled export (also at the last progress call) leaves an existing
    // file as it was.
    {
        QFile f(dir.filePath("keep.csv"));
        ASSERT_TRUE(f.open(QIODevice::WriteOnly));
        f.write("old\n");
    }
    for (const int32_t stop_at : {1, 4}) {
        err.clear();
        EXPECT_FALSE(exportTracesWith(csv, dir.filePath("keep.csv"), &src, range, {},
                                      [stop_at](int32_t done, int32_t) { return done < stop_at; }, err));
        EXPECT_EQ(err, "Export cancelled.");
        QFile f(dir.filePath("keep.csv"));
        ASSERT_TRUE(f.open(QIODevice::ReadOnly));
        EXPECT_EQ(f.readAll(), QByteArray("old\n")) << stop_at;
    }

    range.shifts = {kAlignDiscardShift, kAlignDiscardShift, kAlignDiscardShift, kAlignDiscardShift};
    err.clear();
    EXPECT_FALSE(exportTracesWith(csv, dir.filePath("b.csv"), &src, range, {}, nullptr, err));
    EXPECT_FALSE(err.isEmpty());
}

TEST(FileFormat, CsvReadsOtherSeparatorsAndAHeaderAndRejectsRaggedRows) {
    QTemporaryDir dir;
    ASSERT_TRUE(dir.isValid());
    auto write = [&](const QString& name, const char* text) {
        QFile f(dir.filePath(name));
        EXPECT_TRUE(f.open(QIODevice::WriteOnly));
        f.write(text);
        return dir.filePath(name).toStdString();
    };
    TrsFile ok;
    std::string err;
    ASSERT_TRUE(openTraceFile(ok, write("ok.csv", "a;b;c\n# a comment\n1;2;3\n\n4.5\t-6e1 7\n"), err)) << err;
    EXPECT_EQ(ok.header().num_traces, 2);
    EXPECT_EQ(row(ok, 1), (std::vector<float>{4.5f, -60.0f, 7.0f}));

    TrsFile ragged;
    EXPECT_FALSE(openTraceFile(ragged, write("ragged.csv", "1,2,3\n4,5\n"), err));
    EXPECT_NE(err.find("line 2"), std::string::npos) << err;

    // An empty field between separators would shift every sample after it.
    TrsFile gap;
    EXPECT_FALSE(openTraceFile(gap, write("gap.csv", "1,2,3\n4,,5\n"), err));
    EXPECT_NE(err.find("line 2"), std::string::npos) << err;
    EXPECT_FALSE(openTraceFile(gap, write("gap2.csv", "1; ;3\n"), err));
    TrsFile trailing;   // one trailing comma, as some exporters write
    ASSERT_TRUE(openTraceFile(trailing, write("trailing.csv", "1,2,3,\n4,5,6,\n"), err)) << err;
    EXPECT_EQ(trailing.header().num_samples, 3);
    EXPECT_EQ(row(trailing, 1), (std::vector<float>{4, 5, 6}));

    TrsFile words;
    EXPECT_FALSE(openTraceFile(words, write("words.csv", "1,2\n3,x\n"), err));
    TrsFile empty;
    EXPECT_FALSE(openTraceFile(empty, write("empty.csv", "\n"), err));
}

// ---------------------------------------------------------------------------
// The built-in formats as writers: TRS, NPY and NPZ through the same export.
// ---------------------------------------------------------------------------

namespace {

// 4 traces of 6 samples (10 t + s) with 2 data bytes each (t, 2 t).
void makeSetWithData(TrsFile& f, std::vector<float>& m, std::vector<uint8_t>& d) {
    m.clear();
    d.clear();
    for (int t = 0; t < 4; t++) {
        for (int s = 0; s < 6; s++) m.push_back(static_cast<float>(10 * t + s));
        d.push_back(static_cast<uint8_t>(t));
        d.push_back(static_cast<uint8_t>(2 * t));
    }
    ASSERT_TRUE(f.openFromArray(m.data(), 4, 6, "with data", d.data(), 2));
}

bool exportAs(const char* id, const QString& path, TrsFile& src, const TraceExportRange& range,
              const std::vector<std::shared_ptr<ITransform>>& pl, QString& err, QString* note = nullptr,
              const std::function<bool(int32_t, int32_t)>& progress = nullptr) {
    int32_t n = 0;
    return exportTracesWith(*builtinTraceFormat(id), path, &src, range, pl, progress, err, &n, note);
}

}  // namespace

TEST(BuiltinFormats, EachWritesWhatOpensAgain) {
    QTemporaryDir dir;
    ASSERT_TRUE(dir.isValid());
    TrsFile src;
    std::vector<float> m;
    std::vector<uint8_t> d;
    makeSetWithData(src, m, d);
    TraceExportRange range;
    range.first_trace = 1;
    range.count = 3;
    range.first_sample = 2;
    range.num_samples = 3;
    for (const char* id : {"trs", "npy", "npz"}) {
        const QString path = dir.filePath(QString("out.%1").arg(id));
        QString err;
        ASSERT_TRUE(exportAs(id, path, src, range, {}, err)) << id << ": " << err.toStdString();
        TrsFile back;
        std::string oerr;
        ASSERT_TRUE(openTraceFile(back, path.toStdString(), oerr)) << id << ": " << oerr;
        ASSERT_EQ(back.header().num_traces, 3) << id;
        ASSERT_EQ(back.header().num_samples, 3) << id;
        for (int t = 0; t < 3; t++) {
            const auto r = row(back, t);
            for (int s = 0; s < 3; s++) EXPECT_EQ(r[s], 10.0f * (t + 1) + 2 + s) << id << " " << t;
            if (std::string(id) != "npy") {
                const auto db = back.readData(t);
                ASSERT_GE(db.size(), 2u) << id;
                EXPECT_EQ(db[0], t + 1) << id;
                EXPECT_EQ(db[1], 2 * (t + 1)) << id;
            }
        }
    }
}

// A TRS export keeps the source's sample coding: values that don't fit are
// clamped, and the export says how many.
TEST(BuiltinFormats, TrsKeepsAnIntegerCodingAndSaysWhatWasClamped) {
    QTemporaryDir dir;
    ASSERT_TRUE(dir.isValid());
    // An int16 TRS file written by hand: 2 traces of 4 samples.
    TrsHeader h;
    h.sample_type = SampleType::INT16;
    const auto hdr = buildTrsHeader(h, 2, 4, 0, true, true);
    const int16_t samples[8] = {1, -2, 300, 30000, 5, 6, -7, 8};
    const QString in_path = dir.filePath("in.trs");
    {
        QFile f(in_path);
        ASSERT_TRUE(f.open(QIODevice::WriteOnly));
        f.write(reinterpret_cast<const char*>(hdr.data()), static_cast<qint64>(hdr.size()));
        f.write(reinterpret_cast<const char*>(samples), sizeof samples);
    }
    TrsFile src;
    std::string oerr;
    ASSERT_TRUE(openTraceFile(src, in_path.toStdString(), oerr)) << oerr;
    ASSERT_EQ(src.header().sample_type, SampleType::INT16);

    TraceExportRange range;
    range.count = 2;
    QString err, note;
    std::vector<std::shared_ptr<ITransform>> times2 = {std::make_shared<ScaleTransform>(2.0f)};
    const QString out_path = dir.filePath("out.trs");
    ASSERT_TRUE(exportAs("trs", out_path, src, range, times2, err, &note)) << err.toStdString();
    EXPECT_TRUE(note.contains("1 sample")) << note.toStdString();   // 30000 × 2 doesn't fit
    TrsFile back;
    ASSERT_TRUE(openTraceFile(back, out_path.toStdString(), oerr)) << oerr;
    EXPECT_EQ(back.header().sample_type, SampleType::INT16);
    const auto r = row(back, 0);
    EXPECT_EQ(r[2], 600.0f);
    EXPECT_EQ(r[3], 32767.0f);
}

// NaN has no integer: an integer-coded export writes 0 and counts it.
TEST(BuiltinFormats, TrsIntegerCodingWritesNanAsZero) {
    QTemporaryDir dir;
    ASSERT_TRUE(dir.isValid());
    TrsHeader h;
    h.sample_type = SampleType::INT16;
    TraceSetShape shape;
    shape.num_traces = 1;
    shape.num_samples = 3;
    shape.source = &h;
    const QString path = dir.filePath("nan.trs");
    QString err;
    auto w = builtinTraceFormat("trs")->create(path, shape, err);
    ASSERT_TRUE(w) << err.toStdString();
    const float samples[3] = {4.0f, std::nanf(""), -5.0f};
    ASSERT_TRUE(w->write(samples, nullptr, err)) << err.toStdString();
    ASSERT_TRUE(w->finish(err)) << err.toStdString();
    EXPECT_TRUE(w->note().contains("1 sample")) << w->note().toStdString();
    TrsFile back;
    std::string oerr;
    ASSERT_TRUE(openTraceFile(back, path.toStdString(), oerr)) << oerr;
    const auto r = row(back, 0);
    EXPECT_EQ(r[0], 4.0f);
    EXPECT_EQ(r[1], 0.0f);
    EXPECT_EQ(r[2], -5.0f);
}

// Cancelled (at the first or last trace) or failing: no file is left behind.
TEST(BuiltinFormats, ACancelledExportLeavesNoFile) {
    QTemporaryDir dir;
    ASSERT_TRUE(dir.isValid());
    TrsFile src;
    makeSet(src);
    TraceExportRange range;
    range.count = 4;
    for (const char* id : {"trs", "npy", "npz"})
        for (const int32_t stop_at : {1, 4}) {
            const QString path = dir.filePath(QString("c%1.%2").arg(stop_at).arg(id));
            QString err;
            EXPECT_FALSE(exportAs(id, path, src, range, {}, err, nullptr,
                                  [stop_at](int32_t done, int32_t) { return done < stop_at; }));
            EXPECT_EQ(err, "Export cancelled.") << id;
            EXPECT_FALSE(QFile::exists(path)) << id << " " << stop_at;
        }
    // A pipeline that leaves nothing: refused before anything is written.
    QString err;
    range.num_samples = 1;
    std::vector<std::shared_ptr<ITransform>> shrink = {std::make_shared<WindowResampleTransform>(8)};
    EXPECT_FALSE(exportAs("npy", dir.filePath("empty.npy"), src, range, shrink, err));
    EXPECT_FALSE(QFile::exists(dir.filePath("empty.npy")));
}

// A result matrix (the t-test curve, the cross-correlation) as a TRS file.
TEST(BuiltinFormats, AMatrixSavesAsTrsAndOpensAgain) {
    QTemporaryDir dir;
    const std::vector<float> m = {1.5f, -2.f, 3.f, 4.25f, 0.f, -6.f};
    const QString path = dir.filePath("m.trs");
    QString err;
    ASSERT_TRUE(saveTrsMatrix(path, m.data(), 2, 3, err)) << err.toStdString();
    TrsFile f;
    std::string e;
    ASSERT_TRUE(f.open(path.toStdString(), e)) << e;
    EXPECT_EQ(f.header().num_traces, 2);
    EXPECT_EQ(f.header().num_samples, 3);
    EXPECT_EQ(f.header().sample_type, SampleType::FLOAT32);
    std::vector<float> row(3);
    ASSERT_GT(f.readSamples(1, 0, 3, row.data()), 0);
    EXPECT_EQ(row, (std::vector<float>{4.25f, 0.f, -6.f}));
    EXPECT_FALSE(saveTrsMatrix(dir.filePath("no/dir/m.trs"), m.data(), 2, 3, err));
}
