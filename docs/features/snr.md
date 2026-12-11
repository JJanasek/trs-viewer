# Signal-to-Noise Ratio

**Analyze → SNR…**

Per-sample SNR — `SNR[s] = Var(E[T[s] | class]) / E[Var(T[s] | class)]` — computed with an online accumulator, so trace count is not bounded by RAM. The noise term averages the variance of the classes that have at least two traces; a class with a single trace counts towards the signal only, so many sparse classes don't inflate the SNR.

Class labels are derived from one auxiliary data byte:

| Class mode | Classes |
|---|---|
| Raw byte value | 256 (0–255) |
| Hamming weight | 9 (0–8) |
| AES S-box output | 256 |
| AES S-box output — Hamming weight | 9 |

The two S-box modes take a **key byte hypothesis** and label each trace by `S-box(data_byte ⊕ key)`, so a correct hypothesis produces a sharper SNR peak. Requires a file with per-trace data bytes.

**First sample** and **Sample count** pick the part of the traces to use. Press **Draw on plot →** and drag across the region on the main plot to set both. The dialog doesn't block the main window, so the plot can be zoomed first; the drawn area is removed from the plot when the dialog closes.

With an alignment on the tab, **Apply last alignment shifts** (on by default) reads every trace moved by its shift, as the t-test and CPA do. Traces the alignment discarded or doesn't cover are left out. A tiled alignment asks which tile.

Accumulator memory is `2 × classes × samples × 8` bytes; the dialog estimates it up front and asks before allocating anything large.
