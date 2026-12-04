#include <gtest/gtest.h>
#include "chain.h"
#include "transform_registry.h"

#include <QSet>

#include <vector>

// The transform registry: what every stage's entry must provide, the Params
// helpers, and a module's stage (modules/clip) going the whole way from its
// entry to a chain step and back.

TEST(TransformRegistry, BuiltinsComeFirstInTheirOriginalOrder) {
    // The first fifteen entries are the drop-down as it always was. The
    // frequency-domain cleaners (11-14) keep their own editors, picked by
    // their position (MainWindow::createTransform's switch); the rest use the
    // ParamSpec dialog.
    const auto& all = TransformRegistry::instance().all();
    ASSERT_GE(all.size(), 15u);
    for (int i = 0; i < 15; i++) {
        const TransformInfo& t = all[static_cast<size_t>(i)];
        EXPECT_EQ(t.editor_index, i < 11 ? -1 : i) << t.id.toStdString();
    }
    EXPECT_EQ(all[0].id, "abs");
    EXPECT_EQ(all[14].id, "demodulate");
}

TEST(TransformRegistry, ParamSpecStagesReadTheirParametersBack) {
    // What the dialog stores is what describe() reads off the stage it built,
    // so a chain step written from a live pipeline matches one written from
    // the dialog.
    for (const TransformInfo& t : TransformRegistry::instance().all()) {
        if (t.params.empty() || !t.describe) continue;
        const std::string id = t.id.toStdString();
        const Params p = normalizedParams(t.params, {});
        auto tx = t.make(p);
        ASSERT_TRUE(tx) << id;
        const Params back = t.describe(*tx);
        for (const ParamSpec& s : t.params) {
            ASSERT_TRUE(back.contains(s.key)) << id << " " << s.key.toStdString();
            EXPECT_NEAR(back[s.key].toVariant().toDouble(), p[s.key].toVariant().toDouble(), 1e-6) << id << " " << s.key.toStdString();
        }
    }
}

TEST(TransformRegistry, EveryEntryIsComplete) {
    QSet<QString> ids;
    for (const TransformInfo& t : TransformRegistry::instance().all()) {
        const std::string id = t.id.toStdString();
        EXPECT_FALSE(ids.contains(t.id)) << id;
        ids.insert(t.id);
        EXPECT_FALSE(t.name.isEmpty()) << id;
        EXPECT_FALSE(t.summary.isEmpty()) << id;
        ASSERT_TRUE(static_cast<bool>(t.make)) << id;
        // An entry without ParamSpecs is built by an editor that returns the
        // stage, so it must be able to read the parameters back.
        if (t.params.empty()) {
            EXPECT_TRUE(static_cast<bool>(t.describe)) << id;
        }
        // A built-in GUI editor returns the stage, so it needs describe().
        if (t.editor_index >= 0) {
            EXPECT_TRUE(static_cast<bool>(t.describe)) << id;
        }

        QSet<QString> keys;
        for (const ParamSpec& p : t.params) {
            EXPECT_FALSE(p.key.isEmpty()) << id;
            EXPECT_FALSE(keys.contains(p.key)) << id << " " << p.key.toStdString();
            keys.insert(p.key);
            EXPECT_LE(p.min, p.max) << id << " " << p.key.toStdString();
        }
    }
}

// A stage with ParamSpecs must build from its defaults, and its name() must
// lead back to its own entry: that is how the pipeline list finds its help.
TEST(TransformRegistry, StagesWithParamSpecsBuildFromTheirDefaults) {
    for (const TransformInfo& t : TransformRegistry::instance().all()) {
        if (t.params.empty()) continue;
        auto tx = TransformRegistry::instance().make(t.id, {});
        ASSERT_NE(tx, nullptr) << t.id.toStdString();
        EXPECT_EQ(TransformRegistry::instance().findForStage(QString::fromStdString(tx->name())), &t)
            << t.id.toStdString() << ": \"" << tx->name() << "\"";
        EXPECT_NE(tx->clone(), nullptr) << t.id.toStdString();
    }
}

TEST(TransformRegistry, FindsTheEntryOfABuiltinStageFromItsName) {
    const auto& r = TransformRegistry::instance();
    const std::vector<std::pair<std::shared_ptr<ITransform>, const char*>> stages = {
        {std::make_shared<AbsTransform>(), "abs"},
        {std::make_shared<MovingAverageTransform>(16), "moving_average"},
        {std::make_shared<WindowResampleTransform>(32, 0.25f), "window_resample"},
        {std::make_shared<StrideResampleTransform>(8), "stride_resample"},
        {std::make_shared<BiquadFilterTransform>(BiquadFilterTransform::FilterType::Notch, 0.2f, 1.0f),
         "filter"},
        {std::make_shared<HarmonicNotchTransform>(0.15f, 3, 18.0f, true, true), "harmonic_notch"},
        {std::make_shared<SpectralExciseTransform>(std::vector<SpectralBand>{{0.4, 0.001}}),
         "spectral_excise"},
        {std::make_shared<PeriodicSubtractTransform>(250.5, 16, 8192, 0.4), "periodic_subtract"},
        {std::make_shared<ComplexDemodulateTransform>(0.55f, 0.02f,
                                                      ComplexDemodulateTransform::Output::Envelope),
         "demodulate"},
    };
    for (const auto& [tx, id] : stages) {
        const TransformInfo* t = r.findForStage(QString::fromStdString(tx->name()));
        ASSERT_NE(t, nullptr) << tx->name();
        EXPECT_EQ(t->id, id) << tx->name();
    }
    EXPECT_EQ(r.findForStage("No Such Stage"), nullptr);
}

TEST(TransformRegistry, RefusesABadEntry) {
    auto& r = TransformRegistry::instance();
    const size_t before = r.all().size();

    TransformInfo dup;
    dup.id = "abs";
    dup.name = "Another Abs";
    dup.make = [](const Params&) { return std::make_shared<AbsTransform>(); };
    EXPECT_FALSE(r.add(dup));

    TransformInfo no_id = dup;
    no_id.id.clear();
    EXPECT_FALSE(r.add(no_id));

    TransformInfo no_make;
    no_make.id = "test_no_make";
    EXPECT_FALSE(r.add(no_make));

    EXPECT_EQ(r.all().size(), before);
}

// ---------------------------------------------------------------------------
// Params
// ---------------------------------------------------------------------------

TEST(Params, MissingOrMistypedValuesGiveTheDefault) {
    const Params p{{"n", 7}, {"x", 0.25}, {"on", true}, {"s", "text"}};
    EXPECT_EQ(paramInt(p, "n"), 7);
    EXPECT_EQ(paramInt(p, "absent", 3), 3);
    EXPECT_EQ(paramInt(p, "s", 3), 3);
    EXPECT_EQ(paramInt(p, "on"), 1);
    EXPECT_DOUBLE_EQ(paramReal(p, "x"), 0.25);
    EXPECT_DOUBLE_EQ(paramReal(p, "s", 1.5), 1.5);
    EXPECT_TRUE(paramBool(p, "on"));
    EXPECT_TRUE(paramBool(p, "n"));
    EXPECT_TRUE(paramBool(p, "absent", true));
    EXPECT_EQ(paramText(p, "s"), "text");
    EXPECT_EQ(paramText(p, "n", "d"), "d");
}

TEST(Params, NormalizedFillsDefaultsAndClamps) {
    const std::vector<ParamSpec> specs = {
        ParamSpec::integer("n", "N", 64, 2, 1000),
        ParamSpec::real("x", "X", 0.5, 0.0, 1.0),
        ParamSpec::boolean("on", "On", true),
        ParamSpec::choice("mode", "Mode", {"a", "b", "c"}, 1),
        ParamSpec::text("s", "S", "dflt"),
    };
    const Params d = normalizedParams(specs, {});
    EXPECT_EQ(paramInt(d, "n"), 64);
    EXPECT_DOUBLE_EQ(paramReal(d, "x"), 0.5);
    EXPECT_TRUE(paramBool(d, "on"));
    EXPECT_EQ(paramInt(d, "mode"), 1);
    EXPECT_EQ(paramText(d, "s"), "dflt");

    const Params c = normalizedParams(specs, {{"n", 5000}, {"x", -3.0}, {"mode", 9}, {"extra", 1}});
    EXPECT_EQ(paramInt(c, "n"), 1000);
    EXPECT_DOUBLE_EQ(paramReal(c, "x"), 0.0);
    EXPECT_EQ(paramInt(c, "mode"), 2);
    EXPECT_EQ(paramInt(c, "extra"), 1);   // not ours: kept as it is

    EXPECT_EQ(describeParams(specs, d), "n=64, x=0.5, on=yes, mode=b, s=dflt");
}

// ---------------------------------------------------------------------------
// A module's stage: modules/clip
// ---------------------------------------------------------------------------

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
