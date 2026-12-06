// core/reg_names against sca-sim-trace: uc_reg_names.json is
// timeline._reg_name_table() dumped from unicorn 2.1.4's arm_const.
#include "reg_names.h"

#include <QFile>
#include <QJsonDocument>
#include <QJsonObject>

#include <gtest/gtest.h>

using namespace emu;

TEST(EmuRegNames, CapstoneNamesMapByName)
{
    EXPECT_EQ(ucRegFromName("r0"), 66);
    EXPECT_EQ(ucRegFromName("r12"), 78);
    EXPECT_EQ(ucRegFromName("sb"), 75);   // capstone's r9
    EXPECT_EQ(ucRegFromName("sl"), 76);
    EXPECT_EQ(ucRegFromName("fp"), 77);
    EXPECT_EQ(ucRegFromName("ip"), 78);
    EXPECT_EQ(ucRegFromName("sp"), 12);
    EXPECT_EQ(ucRegFromName("r13"), 12);
    EXPECT_EQ(ucRegFromName("lr"), 10);
    EXPECT_EQ(ucRegFromName("r14"), 10);
    EXPECT_EQ(ucRegFromName("pc"), 11);
    EXPECT_EQ(ucRegFromName("r15"), 11);
    EXPECT_EQ(ucRegFromName("apsr"), 1);
    EXPECT_EQ(ucRegFromName("cpsr"), 3);
    EXPECT_EQ(ucRegFromName("itstate"), 9);
    EXPECT_EQ(ucRegFromName("d0"), 14);
    EXPECT_EQ(ucRegFromName("s0"), 79);
    EXPECT_EQ(ucRegFromName("SB"), 75);   // upper() of the name
    EXPECT_EQ(ucRegFromName("invalid"), 0);
    EXPECT_EQ(ucRegFromName(""), -1);
    EXPECT_EQ(ucRegFromName("q0x"), -1);
    EXPECT_EQ(ucRegFromName("r16"), -1);
}

TEST(EmuRegNames, TimelineNamesEqualPython)
{
    QFile f(TRS_EMU_TEST_DATA "/uc_reg_names.json");
    ASSERT_TRUE(f.open(QIODevice::ReadOnly));
    const QJsonObject ref = QJsonDocument::fromJson(f.readAll()).object();
    ASSERT_GT(ref.size(), 100);
    for (auto it = ref.begin(); it != ref.end(); ++it) {
        const int id = it.key().toInt();
        EXPECT_EQ(timelineRegName(id), it.value().toString().toStdString()) << "id " << id;
    }
    EXPECT_EQ(timelineRegName(75), "r9");
    EXPECT_EQ(timelineRegName(78), "r12");
    EXPECT_EQ(timelineRegName(12), "sp");
    EXPECT_EQ(timelineRegName(100000), "reg100000");
}
