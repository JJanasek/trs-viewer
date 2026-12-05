// The non-inline parts of gui_common.h.
#include "gui_common.h"

#include <algorithm>

AlignmentGroup addAlignmentGroup(QFormLayout* fl, const TraceAlignment& al, int64_t num_samples,
                                 QSpinBox* sp_first, QSpinBox* sp_count, const AlignmentGroupOptions& opt) {
    const bool present = al.present() && !al.shifts.empty();
    const bool tiled = present && al.tile_size > 0;
    const bool usable = present && (!tiled || opt.allow_tiled);
    const int32_t n_tiles = tiled ? static_cast<int32_t>(std::max<int64_t>(1, num_samples / al.tile_size)) : 1;
    const int n_traces = static_cast<int>(al.shifts.size()) / std::max(1, tiled ? n_tiles : 1);
    const int n_discarded = static_cast<int>(std::count(al.shifts.begin(), al.shifts.end(), kAlignDiscardShift));

    AlignmentGroup g;
    g.box = new QGroupBox("Alignment");
    auto* fl_a = new QFormLayout(g.box);
    g.apply = new QCheckBox("Apply last alignment shifts");
    g.apply->setChecked(usable);
    g.apply->setEnabled(usable);
    QString tip;
    if (!present) {
        tip = "No alignment has been applied to the main view yet.";
    } else if (!usable) {
        tip = "The last alignment run used tiling, which this analysis doesn't support yet.";
    } else {
        if (!opt.purpose.isEmpty()) tip = opt.purpose + "\n\n";
        tip += QString("Shifts from the last alignment run: %1 traces from %2, %3. Ticking it fills in "
                       "the aligned range; you can then narrow it to any part. Traces outside the "
                       "alignment are left out.")
                   .arg(n_traces).arg(al.first_trace)
                   .arg(tiled ? QString("%1 tiles of %2 samples").arg(n_tiles).arg(al.tile_size)
                              : QString("samples %1–%2").arg(al.first_sample)
                                    .arg(al.first_sample + al.n_samples - 1));
        if (n_discarded > 0)
            tip += QString(" %1 of those are marked discarded and are skipped.").arg(n_discarded);
    }
    g.apply->setToolTip(tip);
    fl_a->addRow(g.apply);

    if (tiled && usable) {
        g.tile = new QSpinBox;
        g.tile->setRange(0, n_tiles - 1);
        g.tile->setValue(std::clamp(al.baked_tile, 0, n_tiles - 1));
        g.tile->setToolTip(QString("Which of the %1 tiles to use — the alignment was computed "
                                   "independently per (trace, tile).").arg(n_tiles));
        g.tile->setEnabled(g.apply->isChecked());
        QObject::connect(g.apply, &QCheckBox::toggled, g.tile, &QSpinBox::setEnabled);
        fl_a->addRow("Tile:", g.tile);
    }

    // Crop away the zero-padded edges a shifted read leaves, so the output
    // is all real samples. Untiled only: per-tile crop ranges wouldn't make
    // one coherent trace.
    if (opt.crop && usable && !tiled) {
        g.crop = new QCheckBox("Crop to common range (no zero-padded edges)");
        g.crop->setToolTip("Narrow the sample window to the range every trace can fill with real "
                           "data at its own shift, instead of padding each trace's edges with "
                           "zeros where its shift ran off the end.");
        g.crop->setEnabled(g.apply->isChecked());
        QObject::connect(g.apply, &QCheckBox::toggled, g.crop, &QCheckBox::setEnabled);
        fl_a->addRow(g.crop);
    }

    // Fills the ranges from the alignment as it is now (a starting point,
    // not a lock).
    QSpinBox* tile = g.tile;
    const TraceAlignment opened = al;
    const auto current = opt.current;
    const bool seed_traces = opt.seed_traces;
    QSpinBox* s_first = opt.s_first;
    QSpinBox* s_count = opt.s_count;
    auto seed = [=]() {
        const TraceAlignment cur = current ? current() : opened;
        if (!cur.present()) return;
        if (seed_traces && sp_first && sp_count) {
            const int32_t tiles = cur.tile_size > 0
                ? static_cast<int32_t>(std::max<int64_t>(1, num_samples / cur.tile_size)) : 1;
            sp_first->setValue(cur.first_trace);
            sp_count->setValue(static_cast<int>(cur.shifts.size()) / tiles);
        }
        if (s_first && s_count) {
            const ResolvedAlignment r = cur.tile(tile ? tile->value() : 0, num_samples);
            s_first->setValue(static_cast<int>(r.first_sample));
            s_count->setValue(static_cast<int>(r.n_samples));
        }
    };
    QObject::connect(g.apply, &QCheckBox::toggled, g.apply, [=](bool on) { if (on) seed(); });
    if (tile && s_first)
        QObject::connect(tile, QOverload<int>::of(&QSpinBox::valueChanged), g.apply, [=](int) {
            if (g.apply->isChecked()) seed();
        });
    if (usable) seed();
    if (fl) fl->addRow(g.box);
    return g;
}
