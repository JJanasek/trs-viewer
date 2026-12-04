// The CSV module's own tests: registered by its extension, and what the
// parser accepts and refuses. Exporting through it is tested with the
// generic export loop (tests/test_file_format.cpp).

#include <gtest/gtest.h>
#include "file_format.h"
#include "npz.h"
#include "trs_test.h"

#include <QFile>
#include <QTemporaryDir>

#include <vector>

TEST(CsvFormat, CsvIsRegisteredAndFoundByExtension) {
    const auto& reg = FileFormatRegistry::instance();
    const FileFormatInfo* csv = reg.find("csv");
    ASSERT_NE(csv, nullptr);
    EXPECT_TRUE(csv->open);
    EXPECT_TRUE(csv->create);
    EXPECT_EQ(reg.forPath("/some/where/Traces.CSV"), csv);
    EXPECT_EQ(reg.forPath("/some/where/traces.trs"), reg.find("trs"));
    EXPECT_EQ(reg.forPath("/some/where/traces"), nullptr);
    EXPECT_TRUE(reg.openPatterns().contains("*.csv"));
}

TEST(CsvFormat, CsvReadsOtherSeparatorsAndAHeaderAndRejectsRaggedRows) {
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
    EXPECT_EQ(trs_test::rowOf(ok, 1), (std::vector<float>{4.5f, -60.0f, 7.0f}));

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
    EXPECT_EQ(trs_test::rowOf(trailing, 1), (std::vector<float>{4, 5, 6}));

    TrsFile words;
    EXPECT_FALSE(openTraceFile(words, write("words.csv", "1,2\n3,x\n"), err));
    TrsFile empty;
    EXPECT_FALSE(openTraceFile(empty, write("empty.csv", "\n"), err));
}
