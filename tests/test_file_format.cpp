#include <gtest/gtest.h>
#include "align.h"
#include "file_format.h"
#include "npz.h"
#include "transform_registry.h"

#include <QDir>
#include <QFile>
#include <QTemporaryDir>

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

// A CSV is read whole into memory: one that needs more than is free is
// refused with an error instead of exhausting it.
TEST(FileFormat, CsvLargerThanFreeMemoryIsRefused) {
    QTemporaryDir dir;
    ASSERT_TRUE(dir.isValid());
    const QString path = dir.filePath("big.csv");
    {
        QFile out(path);
        ASSERT_TRUE(out.open(QIODevice::WriteOnly));
        QByteArray line("t0");
        for (int i = 1; i < 1000; i++) line += ",t" + QByteArray::number(i);
        out.write(line + "\n");                     // a header
        line = "1";
        for (int i = 1; i < 1000; i++) line += ",1";
        for (int t = 0; t < 600; t++) out.write(line + "\n");   // 600 000 samples: 2.4 MB
    }
    TrsFile f;
    std::string err;
    qputenv("TRS_MEMORY_AVAILABLE_MB", "1");
    EXPECT_FALSE(openTraceFile(f, path.toStdString(), err));
    EXPECT_NE(err.find("more memory than is free"), std::string::npos) << err;
    EXPECT_FALSE(f.isOpen());

    qputenv("TRS_MEMORY_AVAILABLE_MB", "64");
    err.clear();
    ASSERT_TRUE(openTraceFile(f, path.toStdString(), err)) << err;
    EXPECT_EQ(f.header().num_traces, 600);
    EXPECT_EQ(f.header().num_samples, 1000);
    EXPECT_EQ(row(f, 599), std::vector<float>(1000, 1.0f));

    // One row that is too wide is refused as well, before it is held whole.
    const QString wide = dir.filePath("wide.csv");
    {
        QFile out(wide);
        ASSERT_TRUE(out.open(QIODevice::WriteOnly));
        QByteArray line("1");
        for (int i = 1; i < 600000; i++) line += ",1";
        out.write(line + "\n" + line + "\n");
    }
    qputenv("TRS_MEMORY_AVAILABLE_MB", "1");
    TrsFile w;
    err.clear();
    EXPECT_FALSE(openTraceFile(w, wide.toStdString(), err));
    EXPECT_NE(err.find("more memory than is free"), std::string::npos) << err;

    // A short first row makes the guess for the whole file too large; a set
    // that fits (100 001 samples, 0.4 MB) is still read.
    const QString uneven = dir.filePath("uneven.csv");
    {
        QFile out(uneven);
        ASSERT_TRUE(out.open(QIODevice::WriteOnly));
        out.write("0\n");
        for (int t = 0; t < 100000; t++) out.write("0.123456789\n");
    }
    TrsFile u;
    err.clear();
    EXPECT_TRUE(openTraceFile(u, uneven.toStdString(), err)) << err;
    EXPECT_EQ(u.header().num_traces, 100001);
    qunsetenv("TRS_MEMORY_AVAILABLE_MB");
}
