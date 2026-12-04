#pragma once

// ---------------------------------------------------------------------------
// Chain: a saveable/loadable, ordered list of high-level operations (add a
// transform, clear the pipeline, align traces, reload live, export) that can
// be authored once via the Chain Editor and replayed with one click instead
// of re-doing the same sequence of dialogs by hand every time.
//
// ChainStep is intentionally a flat struct rather than a real tagged union —
// every field is a plain int/double/bool/QString, so JSON (de)serialization
// in saveChain()/loadChain() is a mechanical field-by-field mapping (only
// the fields relevant to a step's `kind` are read/written, via a switch).
// A module's own step (Kind::Module) is the exception: an id and a JSON
// object of parameters, described by the chain step registry
// (chain_step_registry.h).
// Execution (turning a step into an actual pipeline/align/export action)
// lives in MainWindow, since it needs the live Dataset/plot state; this
// header only owns the step data model, its JSON persistence, and the
// AddTransform step's two-way mapping to/from a real ITransform instance
// (through the transform registry, transform_registry.h).
// ---------------------------------------------------------------------------

#include "processing.h"
#include "pattern_align.h"

#include <QJsonObject>
#include <QString>

#include <cstdint>
#include <memory>
#include <vector>

// The formats an Export step writes, by ChainStep::export_format. The order
// is stored in chain files: append only.
struct ChainExportFormat {
    const char* id;       // FileFormatRegistry id
    const char* name;     // in the step list and the dialog
    const char* filter;   // file dialog filter
};
inline constexpr ChainExportFormat kChainExportFormats[3] = {
    {"trs", "TRS", "TRS files (*.trs)"},
    {"npy", "NPY", "NumPy files (*.npy)"},
    {"npz", "NPZ", "NumPy archives (*.npz)"},
};
// The step's format; an out-of-range index falls back to the nearest.
inline const ChainExportFormat& chainExportFormat(int index) {
    return kChainExportFormats[index < 0 ? 0 : index > 2 ? 2 : index];
}

struct ChainStep {
    enum class Kind {
        AddTransform, ClearPipeline, Align, Reload, Export,
        ExportShifts, LoadShifts, RunTTest,
        AlignPatterns,
        Module,       // a module's step: chain_step_registry.h
    };
    Kind kind = Kind::AddTransform;

    // --- AddTransform --------------------------------------------------
    // Which stage, by its id in the transform registry (transform_registry.h),
    // and its parameters as that entry's make() reads them. A chain file from
    // before stages had ids (a number and fixed fields) is converted to this
    // when it is loaded; a number this build doesn't know becomes an id no
    // entry has, so buildTransformFromStep() returns nullptr for it.
    QString     transform_id;
    QJsonObject transform_params;

    // --- Module ---------------------------------------------------------
    // Which step, by its id in the chain step registry, and its parameters as
    // that entry reads them. Kept as they are for an id this build doesn't
    // know, so such a chain still loads and saves.
    QString     module_kind;
    QJsonObject module_params;

    // --- Align (mirrors onAlignTraces()'s parameter set; region/search are
    //     in pipeline-processed sample units, exactly like that dialog) ---
    int     align_method    = 0;     // 0 = Peak, 1 = Cross-correlation
    int32_t first_trace     = 0;
    int32_t trace_count     = 0;
    int32_t ref_offset      = 0;     // reference trace index within [0, trace_count)
    int32_t ref_count       = 1;     // >1 averages this many consecutive traces
                                      // starting at ref_offset into the template
                                      // instead of using ref_offset alone — see
                                      // alignByPeak/alignByXCorr's ref_trace_count.
    int64_t ref_first       = 0;     // processed-sample units
    int64_t ref_len         = 0;     // processed-sample units
    int32_t search_half     = 0;     // processed-sample units
    bool    peak_use_abs    = true;  // Peak only
    bool    discard_enabled = false; // XCorr only
    double  min_corr        = 0.5;   // XCorr only
    int     output_mode     = 0;     // 0 = avg-pad, 1 = zero-pad, 2 = crop
    int32_t align_tile_size    = 0;  // 0 = untiled; >0 = per-(trace,tile) alignment,
                                      // see Dataset::align_tile_size.
    int32_t align_preview_tile = 0;  // which tile's preview to bake on Apply — there's
                                      // no dialog at execution time to ask, unlike the
                                      // interactive "Apply to Main View" button.

    // --- Export -----------------------------------------------------------
    int     export_format      = 0;  // index into kChainExportFormats
    int32_t exp_first          = 0;
    int32_t exp_count          = 0;
    bool    use_last_alignment = true;
    QString path;                    // empty => prompt via QFileDialog when this step runs
    // ExportShifts/LoadShifts also use `path` (same empty-means-prompt rule);
    // ExportShifts writes activeDs().align_shifts, LoadShifts sets it.
    bool    export_crop        = false; // Export only: crop the output window to the
                                        // range every exported trace can fill with real
                                        // samples, instead of zero-padding each trace's
                                        // edges where its shift ran off the data. Ignored
                                        // when the alignment is tiled (the window is then
                                        // one tile's own bounds).
    int32_t tile_idx           = -1; // Export/RunTTest only: which tile's shifts+window to
                                      // use when use_last_alignment and the dataset's
                                      // alignment is tiled. -1 = unset (JSON backward
                                      // compat) — treated as tile 0 at run time.

    // --- RunTTest (mirrors onRunTTest()'s parameter set; reuses
    //     first_trace/trace_count above for the trace range,
    //     use_last_alignment above for its own alignment checkbox, and
    //     tile_idx above for which tile to run when tiled) ----------------
    int64_t ttest_first_sample = 0;
    int64_t ttest_n_samples    = 0;  // 0 = all
    int32_t ttest_byte_idx     = 0;  // ignored when the file has a "ttest" param
    uint8_t ttest_bit_mask     = 0xFF;  // group 1: the byte has one of these bits (GroupBy)
    bool    ttest_abs          = false; // report |t| instead of the signed t-statistic

    // One-line label for the Chain Editor's step list.
    // AlignPatterns: the pattern definitions — the shifts are recomputed when
    // the chain runs. first_trace / trace_count are reused (trace_count 0 =
    // every trace); the template settings live in each PatternDef.
    std::vector<PatternDef> pattern_defs;
    bool    pattern_strip      = true;   // remove the pipeline stages afterwards

    // RunTTest: test options (see TTestOptions) and the pattern source.
    int     ttest_order        = 1;
    int32_t ttest_integrate    = 1;
    bool    ttest_sanity       = false;
    bool    ttest_show_first   = true;
    bool    ttest_use_patterns = false;  // every aligned pattern, joined

    QString summary() const;
};

// One step as stored in a chain file, for other files that embed steps
// (trs-cli models and recipes). Unknown kind: false with err set.
QJsonObject chainStepToJson(const ChainStep& s);
bool chainStepFromJson(const QJsonObject& o, ChainStep& s, QString& err);

bool saveChain(const QString& path, const std::vector<ChainStep>& steps, QString& err);
bool loadChain(const QString& path, std::vector<ChainStep>& steps, QString& err);

// Builds the stage of an AddTransform step from the transform registry, no
// dialogs. Returns nullptr for an id this build doesn't know.
std::shared_ptr<ITransform> buildTransformFromStep(const ChainStep& step);

// An AddTransform step for the registry entry `id` with these parameters.
ChainStep makeTransformStep(const QString& id, const QJsonObject& params);

// The reverse of buildTransformFromStep: an AddTransform step that rebuilds
// `tx`, read back out of it by the registry entry's describe(). `id` must be
// the entry that built tx. Used when a stage comes from an editor that returns
// the ITransform itself (transform_editor.h).
ChainStep describeTransformStep(const QString& id, const ITransform& tx);
