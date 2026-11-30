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
// Execution (turning a step into an actual pipeline/align/export action)
// lives in MainWindow, since it needs the live Dataset/plot state; this
// header only owns the step data model, its JSON persistence, and the
// AddTransform step's two-way mapping to/from a real ITransform instance.
// ---------------------------------------------------------------------------

#include "processing.h"
#include "pattern_align.h"

#include <QJsonObject>
#include <QString>

#include <cstdint>
#include <memory>
#include <vector>

struct ChainStep {
    enum class Kind {
        AddTransform, ClearPipeline, Align, Reload, Export,
        ExportShifts, LoadShifts, RunTTest,
        AlignPatterns,
    };
    Kind kind = Kind::AddTransform;

    // --- AddTransform --------------------------------------------------
    // transform_type is the combo_transform_ index (0-14, see
    // MainWindow::createTransform()) — reused directly as the type tag so
    // building/describing a step never needs runtime type detection: the
    // caller already knows which concrete ITransform subclass idx maps to.
    int    transform_type = 0;
    int    i_window  = 0;   // MovingAverage / WindowResample / STFT window size
    int    i_stride  = 0;   // StrideResample stride
    int    i_hop     = 0;   // STFT hop size (derived from overlap at author time)
    double d_overlap = 0.0; // WindowResample / STFT overlap, 0-1
    double d_value   = 0.0; // Offset value / Scale factor / GaussianNoise std
    double d_q       = 0.0; // Biquad Q
    double d_cutoff  = 0.0; // Biquad cutoff (fraction of Nyquist)
    int    i_choice  = 0;   // FFT/STFT window-function index, or Biquad filter-type index

    // --- Narrowband interference removal (transform_type 10/11/12) -------
    // All default to the pre-existing behaviour, so a chain.json written
    // before these existed loads unchanged: zero_phase off leaves Filter
    // causal, and an absent band list leaves Spectral Excise a no-op.
    bool   zero_phase  = false; // Filter / Harmonic Notch: forward-backward pass
    bool   odd_only    = false; // Harmonic Notch: notch only odd multiples of f0
    int    n_harmonics = 0;     // Harmonic Notch: how many multiples to notch
    int    phase_mode  = 0;     // Spectral Excise: 0 = keep phase, 1 = randomise
    // Spectral Excise band list, encoded by encodeSpectralBands() — a flat
    // string because this struct has no list type (see the header comment).
    QString bands;

    // --- Periodic subtraction (13) / complex demodulation (14) -----------
    double  d_period      = 0.0; // Periodic Subtract: period in samples; 0 = auto-estimate
    int64_t period_min    = 8;   // ...and the auto-estimate search range,
    int64_t period_max    = 100000; //   in samples
    double  d_period_corr = 0.3; // ...and the correlation a candidate must reach
    double  d_bandwidth   = 0.0; // Demodulate: half-bandwidth (fraction of Nyquist).
                                  // Demodulate reuses d_cutoff for its centre
                                  // frequency and i_choice for its output mode,
                                  // both of which mean exactly what they do for
                                  // the other frequency-domain stages.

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
    int     export_format      = 0;  // 0 = TRS, 1 = NPY, 2 = NPZ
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

// Non-interactive counterpart of MainWindow::createTransform(): builds a
// fresh ITransform directly from a step's stored fields, no dialogs.
// Returns nullptr for an unrecognised transform_type.
std::shared_ptr<ITransform> buildTransformFromStep(const ChainStep& step);

// The reverse direction — reads a just-constructed transform's own
// parameters back out via its public getters into a ChainStep, given the
// combo_transform_ index that was used to create it (so, like
// buildTransformFromStep, no runtime type detection is needed: the caller
// already knows tx's concrete type from idx). Used when authoring an
// AddTransform step: call MainWindow::createTransform(idx) as normal, then
// describeTransformStep(idx, *tx) to capture it into the chain.
ChainStep describeTransformStep(int transform_type, const ITransform& tx);
