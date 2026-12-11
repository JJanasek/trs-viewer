# Static SNR

**Analyze → Static SNR |μ/σ|…**

Per-sample `|mean / standard deviation|` across the selected traces — no class labels and no data bytes required. A quick way to see which regions of a trace carry stable structure versus noise. The result window reports min/max/average and exports to `.npy` or PDF.

**First sample** and **Sample count** pick the part of the traces to use. Press **Draw on plot →** and drag across the region on the main plot to set both. The dialog doesn't block the main window, so the plot can be zoomed first; the drawn area is removed from the plot when the dialog closes.

With an alignment on the tab, **Apply last alignment shifts** reads the traces as aligned; traces the alignment discarded or doesn't cover are left out.
