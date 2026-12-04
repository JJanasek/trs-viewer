#include <gtest/gtest.h>
#include "chain.h"
#include "processing.h"
#include "ta/dataset.h"

#include <QFile>
#include <QJsonDocument>
#include <QJsonObject>
#include <QJsonArray>
#include <QTemporaryDir>

#include <memory>
#include <vector>

// ---------------------------------------------------------------------------
// Chain persistence for the narrowband-interference transforms.
//
// A chain is the feature that lets a whole workflow be replayed later, so a
// field that round-trips incorrectly does not fail loudly — it silently
// replays a *different* analysis than the one that was authored. These are the
// guards for the five fields added for zero-phase filtering, harmonic notching
// and spectral excision.
// ---------------------------------------------------------------------------

namespace {

// Saves one step, loads it back, and returns what came out.
ChainStep roundTrip(const ChainStep& in) {
    QTemporaryDir dir;
    EXPECT_TRUE(dir.isValid());
    const QString path = dir.filePath("chain.json");

    QString err;
    EXPECT_TRUE(saveChain(path, {in}, err)) << err.toStdString();

    std::vector<ChainStep> out;
    EXPECT_TRUE(loadChain(path, out, err)) << err.toStdString();
    EXPECT_EQ(out.size(), 1u);
    return out.empty() ? ChainStep{} : out[0];
}

// Writes a chain.json by hand with an AddTransform step in the format from
// before stages had ids (a number and one fixed set of fields).
QString writeLegacyChain(const QTemporaryDir& dir, int transform_type) {
    QJsonObject step;
    step["kind"]           = "add_transform";
    step["transform_type"] = transform_type;
    step["i_window"]       = 64;
    step["i_stride"]       = 4;
    step["i_hop"]          = 32;
    step["d_overlap"]      = 0.5;
    step["d_value"]        = 1.25;
    step["d_q"]            = 0.707;
    step["d_cutoff"]       = 0.1;
    step["i_choice"]       = 3;
    QJsonArray arr; arr.append(step);
    // Matches saveChain()'s real layout: a top-level object with a "steps"
    // array, as the chain*.json files in the repo are written.
    QJsonObject root;
    root["steps"] = arr;
    const QString path = dir.filePath("legacy.json");
    QFile f(path);
    EXPECT_TRUE(f.open(QIODevice::WriteOnly));
    f.write(QJsonDocument(root).toJson());
    f.close();
    return path;
}

} // namespace

// ---------------------------------------------------------------------------
// Filter — the zero-phase flag
// ---------------------------------------------------------------------------

TEST(ChainFilter, ZeroPhaseSurvivesRoundTrip) {
    for (bool zp : {false, true}) {
        const ChainStep s = makeTransformStep("filter", {
            {"type", static_cast<int>(BiquadFilterTransform::FilterType::Notch)},
            {"cutoff", 0.42}, {"q", 12.5}, {"zero_phase", zp}});

        const ChainStep got = roundTrip(s);
        EXPECT_EQ(got.transform_id, "filter");
        EXPECT_EQ(got.transform_params.value("zero_phase").toBool(), zp);
        EXPECT_NEAR(got.transform_params.value("cutoff").toDouble(), 0.42, 1e-9);
        EXPECT_NEAR(got.transform_params.value("q").toDouble(), 12.5, 1e-9);

        auto tx = buildTransformFromStep(got);
        ASSERT_NE(tx, nullptr);
        auto* f = dynamic_cast<BiquadFilterTransform*>(tx.get());
        ASSERT_NE(f, nullptr);
        EXPECT_EQ(f->type(), BiquadFilterTransform::FilterType::Notch);
        EXPECT_EQ(f->zeroPhase(), zp);
        EXPECT_EQ(f->requiresWholeTrace(), zp);
    }
}

TEST(ChainFilter, DescribeThenBuildPreservesZeroPhase) {
    BiquadFilterTransform tx(BiquadFilterTransform::FilterType::Bandpass, 0.3f, 4.0f);
    tx.setZeroPhase(true);
    const ChainStep s = describeTransformStep("filter", tx);
    EXPECT_TRUE(s.transform_params.value("zero_phase").toBool());

    auto rebuilt = buildTransformFromStep(s);
    auto* f = dynamic_cast<BiquadFilterTransform*>(rebuilt.get());
    ASSERT_NE(f, nullptr);
    EXPECT_TRUE(f->zeroPhase());
    EXPECT_EQ(f->type(), BiquadFilterTransform::FilterType::Bandpass);
    EXPECT_NEAR(f->cutoff(), 0.3f, 1e-6);
    EXPECT_NEAR(f->q(), 4.0f, 1e-6);
}

// ---------------------------------------------------------------------------
// Harmonic Notch
// ---------------------------------------------------------------------------

namespace {
ChainStep harmonicNotchStep() {
    return makeTransformStep("harmonic_notch", {
        {"f0", 0.125}, {"harmonics", 7}, {"q", 33.5}, {"odd_only", true}, {"zero_phase", true}});
}
}  // namespace

TEST(ChainHarmonicNotch, RoundTripsEveryField) {
    const ChainStep got = roundTrip(harmonicNotchStep());
    EXPECT_EQ(got.transform_params, harmonicNotchStep().transform_params);

    auto tx = buildTransformFromStep(got);
    auto* n = dynamic_cast<HarmonicNotchTransform*>(tx.get());
    ASSERT_NE(n, nullptr);
    EXPECT_NEAR(n->f0(), 0.125f, 1e-6);
    EXPECT_EQ(n->harmonics(), 7);
    EXPECT_NEAR(n->q(), 33.5f, 1e-4);
    EXPECT_TRUE(n->oddOnly());
    EXPECT_TRUE(n->zeroPhase());
}

TEST(ChainHarmonicNotch, DescribeThenBuildIsIdentity) {
    HarmonicNotchTransform tx(0.2f, 4, 15.0f, /*odd_only=*/false, /*zero_phase=*/false);
    const ChainStep s = describeTransformStep("harmonic_notch", tx);
    auto rebuilt = buildTransformFromStep(s);
    auto* n = dynamic_cast<HarmonicNotchTransform*>(rebuilt.get());
    ASSERT_NE(n, nullptr);
    EXPECT_NEAR(n->f0(), tx.f0(), 1e-6);
    EXPECT_EQ(n->harmonics(), tx.harmonics());
    EXPECT_NEAR(n->q(), tx.q(), 1e-4);
    EXPECT_EQ(n->oddOnly(), tx.oddOnly());
    EXPECT_EQ(n->zeroPhase(), tx.zeroPhase());
    EXPECT_EQ(n->activeNotches(), tx.activeNotches());
}

TEST(ChainHarmonicNotch, SummaryMentionsItsShape) {
    const QString sum = harmonicNotchStep().summary();
    EXPECT_TRUE(sum.contains("Harmonic Notch")) << sum.toStdString();
    EXPECT_TRUE(sum.contains("odd"))            << sum.toStdString();
    EXPECT_TRUE(sum.contains("zero-phase"))     << sum.toStdString();
}

// ---------------------------------------------------------------------------
// Spectral Excise
// ---------------------------------------------------------------------------

TEST(ChainSpectralExcise, BandListRoundTrips) {
    const std::vector<SpectralBand> bands{
        {0.125, 0.0012}, {0.25, 0.0012}, {0.5, 0.004}, {0.9876543, 1e-6}};

    const ChainStep s = makeTransformStep("spectral_excise", {
        {"bands", QString::fromStdString(encodeSpectralBands(bands))}, {"phase", 1}});

    const ChainStep got = roundTrip(s);
    EXPECT_EQ(got.transform_params.value("phase").toInt(), 1);

    auto tx = buildTransformFromStep(got);
    auto* e = dynamic_cast<SpectralExciseTransform*>(tx.get());
    ASSERT_NE(e, nullptr);
    ASSERT_EQ(e->bands().size(), bands.size());
    for (size_t i = 0; i < bands.size(); ++i) {
        EXPECT_NEAR(e->bands()[i].center,    bands[i].center,    1e-9);
        EXPECT_NEAR(e->bands()[i].halfwidth, bands[i].halfwidth, 1e-12);
    }
    EXPECT_EQ(e->phaseMode(), SpectralExciseTransform::PhaseMode::Randomize);
    EXPECT_TRUE(e->requiresWholeTrace());
}

TEST(ChainSpectralExcise, DescribeThenBuildIsIdentity) {
    SpectralExciseTransform tx({{0.3, 0.001}, {0.6, 0.002}},
                                SpectralExciseTransform::PhaseMode::Preserve);
    const ChainStep s = describeTransformStep("spectral_excise", tx);
    EXPECT_EQ(s.transform_params.value("phase").toInt(), 0);
    EXPECT_FALSE(s.transform_params.value("bands").toString().isEmpty());

    auto rebuilt = buildTransformFromStep(s);
    auto* e = dynamic_cast<SpectralExciseTransform*>(rebuilt.get());
    ASSERT_NE(e, nullptr);
    ASSERT_EQ(e->bands().size(), 2u);
    EXPECT_NEAR(e->bands()[0].center, 0.3, 1e-9);
    EXPECT_NEAR(e->bands()[1].halfwidth, 0.002, 1e-12);
    EXPECT_EQ(e->phaseMode(), SpectralExciseTransform::PhaseMode::Preserve);
}

// A corrupt band string must degrade to a stage that does nothing, never to a
// stage that excises bands nobody asked for.
TEST(ChainSpectralExcise, CorruptBandListBecomesANoOp) {
    const ChainStep s = makeTransformStep("spectral_excise", {{"bands", "not-a-band-list"}});

    auto tx = buildTransformFromStep(s);
    auto* e = dynamic_cast<SpectralExciseTransform*>(tx.get());
    ASSERT_NE(e, nullptr);
    EXPECT_TRUE(e->bands().empty());

    // ...and a no-op stage really is a no-op on data.
    std::vector<float> x(1024);
    for (size_t i = 0; i < x.size(); ++i)
        x[i] = static_cast<float>(std::sin(0.1 * static_cast<double>(i)));
    const std::vector<float> before = x;
    e->reset();
    e->apply(x.data(), static_cast<int64_t>(x.size()), 0);
    for (size_t i = 0; i < x.size(); ++i) EXPECT_FLOAT_EQ(x[i], before[i]);
}

TEST(ChainSpectralExcise, EmptyBandListRoundTrips) {
    const ChainStep got = roundTrip(makeTransformStep("spectral_excise", {{"bands", ""}}));
    auto tx = buildTransformFromStep(got);
    auto* e = dynamic_cast<SpectralExciseTransform*>(tx.get());
    ASSERT_NE(e, nullptr);
    EXPECT_TRUE(e->bands().empty());
}

// ---------------------------------------------------------------------------
// Chain files from before stages had ids
// ---------------------------------------------------------------------------

// A chain saved now names the stage by id, and loads as the same stage.
TEST(ChainCompat, SavedFileNamesTheStageById) {
    QTemporaryDir dir;
    ASSERT_TRUE(dir.isValid());
    const QString path = dir.filePath("chain.json");
    QString err;
    ASSERT_TRUE(saveChain(path, {makeTransformStep("moving_average", {{"window", 48}})}, err));

    QFile f(path);
    ASSERT_TRUE(f.open(QIODevice::ReadOnly));
    const QJsonObject step =
        QJsonDocument::fromJson(f.readAll()).object().value("steps").toArray().at(0).toObject();
    EXPECT_EQ(step.value("transform").toString(), "moving_average");
    EXPECT_EQ(step.value("params").toObject().value("window").toInt(), 48);
    EXPECT_FALSE(step.contains("transform_type"));
}

TEST(ChainCompat, DescribeThenBuildIsTheSameStageForEveryType) {
    // describeTransformStep and buildTransformFromStep go through one registry
    // entry; a mismatch would rebuild a different transform than was authored.
    std::vector<std::pair<const char*, std::shared_ptr<ITransform>>> all = {
        {"abs",               std::make_shared<AbsTransform>()},
        {"negate",            std::make_shared<NegateTransform>()},
        {"moving_average",    std::make_shared<MovingAverageTransform>(16)},
        {"window_resample",   std::make_shared<WindowResampleTransform>(32, 0.25f)},
        {"stride_resample",   std::make_shared<StrideResampleTransform>(8)},
        {"offset",            std::make_shared<OffsetTransform>(2.5f)},
        {"scale",             std::make_shared<ScaleTransform>(3.5f)},
        {"fft_magnitude",     std::make_shared<FFTMagnitudeTransform>(FFTMagnitudeTransform::Window::Hamming)},
        {"stft_magnitude",    std::make_shared<STFTMagnitudeTransform>(128, 64)},
        {"gaussian_noise",    std::make_shared<GaussianNoiseTransform>(0.25f)},
        {"filter",            std::make_shared<BiquadFilterTransform>(
                                  BiquadFilterTransform::FilterType::Highpass, 0.2f, 1.0f)},
        {"harmonic_notch",    std::make_shared<HarmonicNotchTransform>(0.15f, 3, 18.0f, true, true)},
        {"spectral_excise",   std::make_shared<SpectralExciseTransform>(
                                  std::vector<SpectralBand>{{0.4, 0.001}})},
        {"periodic_subtract", std::make_shared<PeriodicSubtractTransform>(250.5, 16, 8192, 0.4)},
        {"demodulate",        std::make_shared<ComplexDemodulateTransform>(
                                  0.55f, 0.02f, ComplexDemodulateTransform::Output::Envelope)},
    };
    for (auto& [id, tx] : all) {
        const ChainStep s = roundTrip(describeTransformStep(id, *tx));
        EXPECT_EQ(s.transform_id, id);
        auto rebuilt = buildTransformFromStep(s);
        ASSERT_NE(rebuilt, nullptr) << id;
        EXPECT_EQ(rebuilt->name(), tx->name()) << id;
        EXPECT_FALSE(s.summary().contains("Unknown transform")) << id;
    }
}

// ---------------------------------------------------------------------------
// Periodic Subtract and Demodulate
// ---------------------------------------------------------------------------

TEST(ChainPeriodicSubtract, ExplicitPeriodRoundTrips) {
    const ChainStep s = makeTransformStep("periodic_subtract", {
        {"period", 137.25},          // fractional, as a real switcher would be
        {"period_min", 16}, {"period_max", 4096}, {"min_corr", 0.55}});

    const ChainStep got = roundTrip(s);
    EXPECT_EQ(got.transform_params, s.transform_params);

    auto tx = buildTransformFromStep(got);
    auto* t = dynamic_cast<PeriodicSubtractTransform*>(tx.get());
    ASSERT_NE(t, nullptr);
    EXPECT_NEAR(t->period(), 137.25, 1e-9);
    EXPECT_EQ(t->autoMin(), 16);
    EXPECT_EQ(t->autoMax(), 4096);
    EXPECT_NEAR(t->autoMinCorrelation(), 0.55, 1e-9);
    EXPECT_TRUE(t->requiresWholeTrace());
}

TEST(ChainPeriodicSubtract, AutoModeRoundTrips) {
    const ChainStep s = makeTransformStep("periodic_subtract", {
        {"period", 0.0},             // 0 = auto-estimate
        {"period_min", 8}, {"period_max", 2048}});

    const ChainStep got = roundTrip(s);
    auto tx = buildTransformFromStep(got);
    auto* t = dynamic_cast<PeriodicSubtractTransform*>(tx.get());
    ASSERT_NE(t, nullptr);
    EXPECT_DOUBLE_EQ(t->period(), 0.0);
    EXPECT_EQ(t->autoMax(), 2048);
    EXPECT_TRUE(got.summary().contains("auto")) << got.summary().toStdString();
}

TEST(ChainDemodulate, RoundTripsBothOutputModes) {
    for (int mode : {0, 1}) {
        const ChainStep s = makeTransformStep("demodulate", {
            {"center", 0.6125}, {"bandwidth", 0.0375}, {"output", mode}});

        const ChainStep got = roundTrip(s);
        EXPECT_EQ(got.transform_params, s.transform_params);

        auto tx = buildTransformFromStep(got);
        auto* t = dynamic_cast<ComplexDemodulateTransform*>(tx.get());
        ASSERT_NE(t, nullptr);
        EXPECT_NEAR(t->center(), 0.6125f, 1e-6);
        EXPECT_NEAR(t->bandwidth(), 0.0375f, 1e-6);
        EXPECT_EQ(t->output() == ComplexDemodulateTransform::Output::Baseband, mode == 1);
        EXPECT_TRUE(t->requiresWholeTrace());
    }
}

// A chain written by a newer build, or with a module this build lacks, can
// name a transform this one has never heard of. That must be reported as
// unavailable, not replayed as something arbitrary.
TEST(ChainCompat, UnknownTransformReturnsNullptr) {
    for (const char* bogus : {"", "no_such_stage", "legacy_15"}) {
        const ChainStep s = makeTransformStep(bogus, {});
        EXPECT_EQ(buildTransformFromStep(s), nullptr) << bogus;
        EXPECT_TRUE(s.summary().contains("Unknown transform"))
            << bogus << " -> " << s.summary().toStdString();
    }
}

// A chain file from before stages had ids is refused with a reason, not
// loaded as something else.
TEST(ChainCompat, PreRegistryChainFilesAreRefused) {
    QTemporaryDir dir;
    ASSERT_TRUE(dir.isValid());
    std::vector<ChainStep> steps;
    QString err;
    EXPECT_FALSE(loadChain(writeLegacyChain(dir, 2), steps, err));
    EXPECT_TRUE(err.contains("transform")) << err.toStdString();
}

// ---------------------------------------------------------------------------
// Pattern alignment and second-order t-test steps
// ---------------------------------------------------------------------------

TEST(ChainPatterns, AlignPatternsRoundTripsEveryField) {
    ChainStep in;
    in.kind          = ChainStep::Kind::AlignPatterns;
    in.first_trace   = 10;
    in.trace_count   = 900;
    in.pattern_strip = false;
    PatternDef a;
    a.name = "key load"; a.raw_start = 1000; a.raw_end = 5000; a.search_half = 320;
    a.method = PatternDef::Method::Peak; a.peak_abs = false; a.min_corr = 0.6f;
    a.ref_offset = 3; a.ref_count = 8; a.refine_raw = false;
    PatternDef b;
    b.name = "round 1"; b.raw_start = 9000; b.raw_end = 12000;
    in.pattern_defs = {a, b};

    const ChainStep out = roundTrip(in);
    EXPECT_EQ(out.kind, ChainStep::Kind::AlignPatterns);
    EXPECT_EQ(out.first_trace, 10);
    EXPECT_EQ(out.trace_count, 900);
    EXPECT_FALSE(out.pattern_strip);
    ASSERT_EQ(out.pattern_defs.size(), 2u);
    const PatternDef& o = out.pattern_defs[0];
    EXPECT_EQ(o.name, "key load");
    EXPECT_EQ(o.raw_start, 1000);
    EXPECT_EQ(o.raw_end, 5000);
    EXPECT_EQ(o.search_half, 320);
    EXPECT_EQ(o.method, PatternDef::Method::Peak);
    EXPECT_FALSE(o.peak_abs);
    EXPECT_FLOAT_EQ(o.min_corr, 0.6f);
    EXPECT_EQ(o.ref_offset, 3);
    EXPECT_EQ(o.ref_count, 8);
    EXPECT_FALSE(o.refine_raw);
    EXPECT_EQ(out.pattern_defs[1].name, "round 1");
    EXPECT_TRUE(out.summary().contains("Align Patterns"));
}

TEST(ChainPatterns, RunTTestKeepsOrderAndPatternOptions) {
    ChainStep in;
    in.kind               = ChainStep::Kind::RunTTest;
    in.first_trace        = 0;
    in.trace_count        = 5000;
    in.ttest_order        = 2;
    in.ttest_integrate    = 9;
    in.ttest_sanity       = true;
    in.ttest_show_first   = false;
    in.ttest_use_patterns = true;
    const ChainStep out = roundTrip(in);
    EXPECT_EQ(out.ttest_order, 2);
    EXPECT_EQ(out.ttest_integrate, 9);
    EXPECT_TRUE(out.ttest_sanity);
    EXPECT_FALSE(out.ttest_show_first);
    EXPECT_TRUE(out.ttest_use_patterns);
    EXPECT_TRUE(out.summary().contains("2nd order"));
    EXPECT_TRUE(out.summary().contains("patterns"));
}

TEST(ChainPatterns, RunTTestKeepsTheBitToSplitOn) {
    ChainStep in;
    in.kind           = ChainStep::Kind::RunTTest;
    in.trace_count    = 100;
    in.ttest_byte_idx = 11;
    in.ttest_bit_mask = 0x02;
    const ChainStep out = roundTrip(in);
    EXPECT_EQ(out.ttest_byte_idx, 11);
    EXPECT_EQ(out.ttest_bit_mask, 0x02);
}

TEST(ChainPatterns, OlderRunTTestStepDefaultsToFirstOrder) {
    ChainStep in;
    in.kind = ChainStep::Kind::RunTTest;
    in.trace_count = 100;
    QJsonObject o;   // what an older file has: none of the new keys
    o["kind"] = "run_ttest";
    o["trace_count"] = 100;
    QJsonArray arr; arr.append(o);
    QJsonObject root; root["steps"] = arr;
    QTemporaryDir dir;
    const QString path = dir.filePath("old.json");
    QFile f(path);
    ASSERT_TRUE(f.open(QIODevice::WriteOnly));
    f.write(QJsonDocument(root).toJson());
    f.close();
    std::vector<ChainStep> out;
    QString err;
    ASSERT_TRUE(loadChain(path, out, err)) << err.toStdString();
    ASSERT_EQ(out.size(), 1u);
    EXPECT_EQ(out[0].ttest_order, 1);
    EXPECT_EQ(out[0].ttest_integrate, 1);
    EXPECT_FALSE(out[0].ttest_use_patterns);
    EXPECT_EQ(out[0].ttest_bit_mask, 0xFF);   // "the byte isn't 0", as it was then
}

// A module's step: its id and parameters go through a chain file as they are,
// whether or not this build knows the id.
TEST(Chain, ModuleStepRoundTrip) {
    ChainStep s;
    s.kind          = ChainStep::Kind::Module;
    s.module_kind   = "some_module_step";
    s.module_params = QJsonObject{{"first", 3}, {"name", "x"}, {"on", true}};
    const QJsonObject o = chainStepToJson(s);
    EXPECT_EQ(o.value("kind").toString(), "module");
    EXPECT_EQ(o.value("module").toString(), "some_module_step");

    ChainStep back;
    QString err;
    ASSERT_TRUE(chainStepFromJson(o, back, err)) << err.toStdString();
    EXPECT_EQ(back.kind, ChainStep::Kind::Module);
    EXPECT_EQ(back.module_kind, s.module_kind);
    EXPECT_EQ(back.module_params, s.module_params);
    EXPECT_TRUE(back.summary().contains("some_module_step"));
}

TEST(Chain, ModuleStepNeedsItsId) {
    ChainStep back;
    QString err;
    EXPECT_FALSE(chainStepFromJson(QJsonObject{{"kind", "module"}}, back, err));
    EXPECT_FALSE(err.isEmpty());
}

// Align and Export steps keep every field, with values that are none of the
// defaults (chain.cpp's field table).
TEST(Chain, AlignAndExportRoundTripEveryField) {
    ChainStep a;
    a.kind = ChainStep::Kind::Align;
    a.align_method = 1;  a.first_trace = 7;  a.trace_count = 90;  a.ref_offset = 3;
    a.ref_count = 4;     a.ref_first = 5'000'000'000LL;  a.ref_len = 321;  a.search_half = 55;
    a.peak_use_abs = false;  a.discard_enabled = true;  a.min_corr = 0.83;  a.output_mode = 2;
    a.align_tile_size = 400;  a.align_preview_tile = 2;
    const ChainStep b = roundTrip(a);
    EXPECT_EQ(b.kind, ChainStep::Kind::Align);
    EXPECT_EQ(b.align_method, 1);       EXPECT_EQ(b.first_trace, 7);   EXPECT_EQ(b.trace_count, 90);
    EXPECT_EQ(b.ref_offset, 3);         EXPECT_EQ(b.ref_count, 4);     EXPECT_EQ(b.ref_first, 5'000'000'000LL);
    EXPECT_EQ(b.ref_len, 321);          EXPECT_EQ(b.search_half, 55);  EXPECT_FALSE(b.peak_use_abs);
    EXPECT_TRUE(b.discard_enabled);     EXPECT_DOUBLE_EQ(b.min_corr, 0.83);
    EXPECT_EQ(b.output_mode, 2);        EXPECT_EQ(b.align_tile_size, 400);  EXPECT_EQ(b.align_preview_tile, 2);

    ChainStep e;
    e.kind = ChainStep::Kind::Export;
    e.export_format = 2;  e.exp_first = 11;  e.exp_count = 22;  e.use_last_alignment = false;
    e.path = "/tmp/x.npz";  e.tile_idx = 3;  e.export_crop = true;
    const ChainStep f = roundTrip(e);
    EXPECT_EQ(f.kind, ChainStep::Kind::Export);
    EXPECT_EQ(f.export_format, 2);  EXPECT_EQ(f.exp_first, 11);  EXPECT_EQ(f.exp_count, 22);
    EXPECT_FALSE(f.use_last_alignment);  EXPECT_EQ(f.path, "/tmp/x.npz");
    EXPECT_EQ(f.tile_idx, 3);  EXPECT_TRUE(f.export_crop);
}

// A step as files store it: the keys are fixed, and a missing one gives the
// ChainStep default.
TEST(Chain, StepsReadByTheirFileKeys) {
    QString err;
    ChainStep s;
    ASSERT_TRUE(chainStepFromJson(QJsonObject{{"kind", "run_ttest"}, {"ttest_bit_mask", 4},
                                              {"ttest_first_sample", 1e10}, {"ttest_abs", true}},
                                  s, err)) << err.toStdString();
    EXPECT_EQ(s.kind, ChainStep::Kind::RunTTest);
    EXPECT_EQ(s.ttest_bit_mask, 4);
    EXPECT_EQ(s.ttest_first_sample, 10'000'000'000LL);
    EXPECT_TRUE(s.ttest_abs);
    EXPECT_EQ(s.tile_idx, -1);           // missing: the default
    EXPECT_TRUE(s.use_last_alignment);
    EXPECT_EQ(s.ttest_order, 1);

    const QJsonObject o = chainStepToJson(s);
    EXPECT_EQ(o.value("kind").toString(), "run_ttest");
    EXPECT_EQ(o.value("ttest_bit_mask").toInt(), 4);
    EXPECT_FALSE(o.contains("align_method"));   // only the kind's own fields

    EXPECT_FALSE(chainStepFromJson(QJsonObject{{"kind", "no_such_step"}}, s, err));
}

// The CLI's pipeline from Chain steps: transforms in order, Clear Pipeline
// restarts, any other step refuses (never run a model without its pipeline).
TEST(ChainPipeline, TransformStepsOnly) {
    std::vector<ChainStep> steps;
    steps.push_back(makeTransformStep("abs", {}));
    ChainStep clear; clear.kind = ChainStep::Kind::ClearPipeline;
    steps.push_back(clear);
    steps.push_back(makeTransformStep("abs", {}));
    steps.push_back(makeTransformStep("negate", {}));
    std::vector<std::shared_ptr<ITransform>> out;
    std::string err;
    ASSERT_TRUE(ta::pipelineFromSteps(steps, "here", out, err)) << err;
    EXPECT_EQ(out.size(), 2u);

    ChainStep align; align.kind = ChainStep::Kind::Align;
    steps.push_back(align);
    EXPECT_FALSE(ta::pipelineFromSteps(steps, "here", out, err));
    EXPECT_EQ(err.rfind("here: only Add Transform", 0), 0u) << err;
}
