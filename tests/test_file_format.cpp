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

// The file format registry, the generic export loop (through a module's
// format, modules/csv), and the built-in formats as writers. The CSV format's
// own parsing is tested in modules/csv/tests/test_csv.cpp.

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

TEST(FileFormat, RegistryStartsWithTheBuiltInFormats) {
    const auto& all = FileFormatRegistry::instance().all();
    ASSERT_GE(all.size(), 4u);
    const char* ids[] = {"trs", "trslist", "npy", "npz"};
    for (size_t i = 0; i < 4; i++) {
        EXPECT_EQ(all[i].id, ids[i]);
        EXPECT_TRUE(static_cast<bool>(all[i].open)) << ids[i];
    }
    EXPECT_FALSE(static_cast<bool>(all[1].create)) << "a trace list is read only";
    EXPECT_EQ(FileFormatRegistry::instance().forPath("/x/A.NPZ"), &all[3]);
    EXPECT_TRUE(FileFormatRegistry::instance().openPatterns().contains("*.trslist"));
}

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
    // Progress comes per batch of traces read in parallel: at the start and
    // at the end at least.
    int calls = 0;
    int32_t last = -1;
    ASSERT_TRUE(exportTracesWith(*FileFormatRegistry::instance().find("csv"), path, &src, range, {},
                                 [&](int32_t done, int32_t total) { calls++; last = done; return total == 3; },
                                 err, &written))
        << err.toStdString();
    EXPECT_EQ(written, 3);
    EXPECT_GE(calls, 2);
    EXPECT_EQ(last, 3);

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
    return exportTracesWith(*FileFormatRegistry::instance().find(id), path, &src, range, pl, progress, err, &n, note);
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

// FFT › Spectra as traces: a window of an int16 file through FFT Magnitude,
// written as float32 (spectra don't fit the capture's coding), with the data
// bytes kept; each row is the FFT Magnitude of that trace's window.
TEST(BuiltinFormats, TrsSpectraOfAWindowAsFloatTraces) {
    QTemporaryDir dir;
    ASSERT_TRUE(dir.isValid());
    TrsHeader h;
    h.sample_type = SampleType::INT16;
    h.data_length = 1;
    const int n = 64;
    const auto hdr = buildTrsHeader(h, 2, n, 1, true, true);
    std::vector<int16_t> tr[2];
    const QString in_path = dir.filePath("in.trs");
    {
        QFile f(in_path);
        ASSERT_TRUE(f.open(QIODevice::WriteOnly));
        f.write(reinterpret_cast<const char*>(hdr.data()), static_cast<qint64>(hdr.size()));
        for (int t = 0; t < 2; t++) {
            const uint8_t data = static_cast<uint8_t>(7 + t);
            f.write(reinterpret_cast<const char*>(&data), 1);
            for (int s = 0; s < n; s++)
                tr[t].push_back(static_cast<int16_t>(20000 * std::sin(0.7 * s * (t + 1)) + 300 * (s % 5)));
            f.write(reinterpret_cast<const char*>(tr[t].data()), n * 2);
        }
    }
    TrsFile src;
    std::string oerr;
    ASSERT_TRUE(openTraceFile(src, in_path.toStdString(), oerr)) << oerr;

    TraceExportRange range;
    range.count = 2;
    range.first_sample = 10;
    range.num_samples = 40;
    range.float_samples = true;
    std::vector<std::shared_ptr<ITransform>> pl = {std::make_shared<FFTMagnitudeTransform>(WindowKind::Hann)};
    const QString out_path = dir.filePath("spectra.trs");
    QString err, note;
    ASSERT_TRUE(exportAs("trs", out_path, src, range, pl, err, &note)) << err.toStdString();
    EXPECT_TRUE(note.isEmpty()) << note.toStdString();   // nothing clamped
    TrsFile back;
    ASSERT_TRUE(openTraceFile(back, out_path.toStdString(), oerr)) << oerr;
    EXPECT_EQ(back.header().sample_type, SampleType::FLOAT32);
    ASSERT_EQ(back.header().num_traces, 2);
    ASSERT_EQ(back.header().num_samples, 40 / 2 + 1);
    for (int t = 0; t < 2; t++) {
        std::vector<float> want(tr[t].begin() + 10, tr[t].begin() + 50);
        FFTMagnitudeTransform fft(WindowKind::Hann);
        ASSERT_EQ(fft.apply(want.data(), 40, 10), 21);
        const auto got = row(back, t);
        int fractional = 0;   // values int16 would have rounded
        for (int b = 0; b < 21; b++) {
            EXPECT_NEAR(got[b], want[b], 1e-3f * std::max(1.0f, std::fabs(want[b]))) << t << " " << b;
            if (got[b] != std::round(got[b])) fractional++;
        }
        EXPECT_GT(fractional, 10);
        const auto db = back.readData(t);
        ASSERT_EQ(db.size(), 1u);
        EXPECT_EQ(db[0], 7 + t);
    }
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
    auto w = FileFormatRegistry::instance().find("trs")->create(path, shape, err);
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
