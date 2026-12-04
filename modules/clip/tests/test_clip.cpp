// The Clip module's own tests, the example of a module test: a file
// modules/<module>/tests/test_*.cpp is built and run without being listed
// anywhere (tests/CMakeLists.txt). The registered stage is also covered by the
// contract every stage keeps (tests/test_module_contract.cpp).

#include <gtest/gtest.h>
#include "chain.h"
#include "transform_registry.h"

#include <vector>

TEST(ClipModule, IsRegisteredAfterTheBuiltins) {
    const TransformInfo* t = TransformRegistry::instance().find("clip");
    ASSERT_NE(t, nullptr) << "modules/ is not linked into this test";
    EXPECT_EQ(t->editor_index, -1);
    EXPECT_GE(t - TransformRegistry::instance().all().data(), 15);
}

TEST(ClipModule, ClipsToTheRange) {
    auto tx = TransformRegistry::instance().make("clip", {{"low", -0.5}, {"high", 2.0}});
    ASSERT_NE(tx, nullptr);
    std::vector<float> x = {-3.0f, -0.5f, 0.0f, 1.5f, 2.0f, 7.0f};
    EXPECT_EQ(tx->apply(x.data(), static_cast<int64_t>(x.size()), 0), 6);
    EXPECT_EQ(x, (std::vector<float>{-0.5f, -0.5f, 0.0f, 1.5f, 2.0f, 2.0f}));
}

TEST(ClipModule, GoesThroughAChainFile) {
    const ChainStep step = makeTransformStep("clip", {{"low", -2.0}, {"high", 0.25}});
    EXPECT_EQ(step.summary(), "Add Transform → Clip (low=-2, high=0.25)");

    QJsonObject json = chainStepToJson(step);
    EXPECT_EQ(json.value("transform").toString(), "clip");
    ChainStep back;
    QString err;
    ASSERT_TRUE(chainStepFromJson(json, back, err)) << err.toStdString();

    auto tx = buildTransformFromStep(back);
    ASSERT_NE(tx, nullptr);
    std::vector<float> x = {-5.0f, 0.0f, 5.0f};
    tx->apply(x.data(), 3, 0);
    EXPECT_EQ(x, (std::vector<float>{-2.0f, 0.0f, 0.25f}));
}
