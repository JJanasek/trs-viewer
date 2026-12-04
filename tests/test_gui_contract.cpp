// The contract of the GUI registries (analyses, chain steps), checked for
// every module linked into the app: a new analysis or chain step is covered
// the moment it registers. Only the entries are read; nothing is shown.

#include <gtest/gtest.h>

#include "analysis_registry.h"
#include "chain_step_registry.h"
#include "transform_editor.h"

#include <QRegularExpression>
#include <QSet>

namespace {
const QRegularExpression kId("^[a-z][a-z0-9_]*$");
}

TEST(GuiContract, NoRegistryRefusedAnEntry) {
    EXPECT_TRUE(AnalysisRegistry::instance().refused().empty())
        << AnalysisRegistry::instance().refused().join(", ").toStdString();
    EXPECT_TRUE(ChainStepRegistry::instance().refused().empty())
        << ChainStepRegistry::instance().refused().join(", ").toStdString();
}

TEST(GuiContract, AnalysesAreComplete) {
    const auto& all = AnalysisRegistry::instance().all();
    EXPECT_GE(all.size(), 8u) << "the modules aren't linked into this test";
    QSet<QString> menu;
    for (const AnalysisInfo& a : all) {
        const std::string id = a.id.toStdString();
        EXPECT_TRUE(kId.match(a.id).hasMatch()) << id << ": ids are lower_snake_case";
        EXPECT_TRUE(static_cast<bool>(a.run)) << id;
        if (a.menu == AnalysisInfo::Menu::None) continue;
        EXPECT_FALSE(a.menu_text.isEmpty()) << id;
        EXPECT_FALSE(a.tooltip.isEmpty()) << id << ": the menu shows it as the status tip";
        const QString plain = QString(a.menu_text).remove('&');
        EXPECT_FALSE(menu.contains(plain)) << id << ": two entries read \"" << plain.toStdString() << "\"";
        menu.insert(plain);
    }
}

TEST(GuiContract, ChainStepsAreComplete) {
    for (const ChainStepInfo& s : ChainStepRegistry::instance().all()) {
        const std::string id = s.id.toStdString();
        EXPECT_TRUE(kId.match(s.id).hasMatch()) << id;
        EXPECT_FALSE(s.menu_text.isEmpty()) << id;
        EXPECT_TRUE(static_cast<bool>(s.run)) << id;
        // The editor's list shows summary(params) of a step as added: with
        // its defaults it must still say something.
        if (s.summary) { EXPECT_FALSE(s.summary({}).isEmpty()) << id; }
    }
}

TEST(GuiContract, EveryStageCanBeAddedFromTheGui) {
    // A stage is added with its own editor, or else with the generic dialog,
    // which needs it to build from its defaults.
    for (const TransformInfo& t : TransformRegistry::instance().all())
        if (!TransformEditorRegistry::instance().find(t.id)) {
            EXPECT_NE(TransformRegistry::instance().make(t.id, {}), nullptr)
                << t.id.toStdString() << " builds from no defaults and has no editor";
        }
    // An editor returns the stage itself: describe() reads it back for the
    // chain step, and its id must be a stage's.
    EXPECT_TRUE(TransformEditorRegistry::instance().refused().empty())
        << TransformEditorRegistry::instance().refused().join(", ").toStdString();
    for (const TransformEditorInfo& e : TransformEditorRegistry::instance().all()) {
        const TransformInfo* t = TransformRegistry::instance().find(e.id);
        ASSERT_NE(t, nullptr) << e.id.toStdString() << ": no such stage";
        EXPECT_TRUE(static_cast<bool>(t->describe)) << e.id.toStdString();
    }
    EXPECT_GE(TransformEditorRegistry::instance().all().size(), 4u);
}
