// Model weights: a template's projection put back on the sample axis.
#include <gtest/gtest.h>

#include "model_weights.h"

#include <QJsonArray>

namespace {

ta::ModelFile twoVariables() {
    ta::ModelFile m;
    m.vars.resize(3);
    m.vars[0].name = "lam.b61";
    m.vars[1].name = "lam.b60";
    m.vars[2].name = "lam.b59";   // not fitted
    m.templates.resize(3);
    // LDA to 1 dimension from 3 points: rows of proj = how much each point counts.
    m.templates[0].pois = {10, 4, 7};
    m.templates[0].proj = Eigen::MatrixXd(3, 1);
    m.templates[0].proj << 0.5, -2.0, 1.0;
    // PCA to 2 dimensions from 2 points.
    m.templates[1].pois = {4, 12};
    m.templates[1].proj = Eigen::MatrixXd(2, 2);
    m.templates[1].proj << 3.0, 4.0, 0.0, 1.0;   // norms 5 and 1
    m.fitted = {1, 1, 0};
    m.meta["samples"] = 16;
    m.meta["first_sample"] = 1000;
    return m;
}

}  // namespace

TEST(ModelWeights, RowNormsPerVariableScaledToOne) {
    ModelWeights w;
    std::string err;
    ASSERT_TRUE(modelWeights(twoVariables(), w, err)) << err;
    EXPECT_EQ(w.L, 16);
    EXPECT_EQ(w.first_sample, 1000);
    EXPECT_TRUE(w.keeps_positions);   // no pipeline
    ASSERT_EQ(w.weight.size(), 3u);
    EXPECT_FLOAT_EQ(w.weight[0][4], 1.0f);    // |-2| the largest
    EXPECT_FLOAT_EQ(w.weight[0][7], 0.5f);
    EXPECT_FLOAT_EQ(w.weight[0][10], 0.25f);
    EXPECT_FLOAT_EQ(w.weight[0][0], 0.0f);
    EXPECT_EQ(w.points[0], (std::vector<int32_t>{4, 7, 10}));   // largest first
    EXPECT_EQ(w.dims[0], 1);
    EXPECT_FLOAT_EQ(w.weight[1][4], 1.0f);
    EXPECT_FLOAT_EQ(w.weight[1][12], 0.2f);
    EXPECT_EQ(w.dims[1], 2);
    EXPECT_TRUE(w.weight[2].empty());          // not fitted: no curve
    const std::vector<float> mx = maxOverVariables(w);
    EXPECT_FLOAT_EQ(mx[4], 1.0f);
    EXPECT_FLOAT_EQ(mx[12], 0.2f);
    EXPECT_FLOAT_EQ(mx[7], 0.5f);
}

TEST(ModelWeights, PlainSamplesWeighOne) {
    ta::ModelFile m = twoVariables();
    m.templates[0].proj.resize(0, 0);   // reduce samples: no projection kept
    ModelWeights w;
    std::string err;
    ASSERT_TRUE(modelWeights(m, w, err)) << err;
    EXPECT_FLOAT_EQ(w.weight[0][4], 1.0f);
    EXPECT_FLOAT_EQ(w.weight[0][10], 1.0f);
    EXPECT_EQ(w.dims[0], 3);
}

TEST(ModelWeights, PositionsAndBadFiles) {
    ta::ModelFile m = twoVariables();
    QJsonArray steps;
    steps.append(QJsonObject{{"type", "decimate"}});
    m.meta["pipeline"] = steps;
    ModelWeights w;
    std::string err;
    ASSERT_TRUE(modelWeights(m, w, err)) << err;
    EXPECT_FALSE(w.keeps_positions);

    m = twoVariables();
    m.meta["samples"] = 8;   // point 12 beyond the window
    EXPECT_FALSE(modelWeights(m, w, err));
    m = twoVariables();
    m.templates.pop_back();
    EXPECT_FALSE(modelWeights(m, w, err));
    m = twoVariables();
    m.meta.remove("samples");
    ASSERT_TRUE(modelWeights(m, w, err)) << err;
    EXPECT_EQ(w.L, 13);   // the last point + 1
}
