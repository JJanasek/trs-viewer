# Trace Alignment

**Process → Align Traces…**

Align a set of traces to a reference using one of two methods:

| Method | Description |
|---|---|
| **Cross-correlation** | Finds the shift that maximises the normalised cross-correlation with the reference trace |
| **Peak alignment** | Aligns the highest-amplitude peak of each trace to the reference peak |

Configure:

| Setting | Meaning |
|---|---|
| **First trace / Count** | The set of traces to align |
| **Reference trace** | Absolute trace index used as the alignment template |
| **Reference region first / length** | The window *within* the reference that is matched against, in pipeline-processed samples |
| **Search half-window ±** | How far each trace may be shifted while searching |
| **Peak mode** | For peak alignment: absolute max `\|v\|` or signed max |
| **Discard below correlation** | Optionally drop traces whose best correlation falls under a threshold |
| **Output mode** | Full trace padded with the trace average · full trace padded with zeros · crop to the common range |

**Calculate Alignment** uses the current pipeline to find shifts. The results table and **Preview Aligned Traces** let you inspect them before activation. Changing the calculation inputs requires a new calculation.

**Use Alignment for This Dataset** activates the shifts for supported analyses and trace exports and shows an aligned preview in the main plot. Editing the pipeline after activation keeps the existing shifts. **Back to Live View** returns to the file-backed plot and keeps the alignment.

**Save Shift Table (CSV)** writes the displayed trace IDs and offsets. You can save the table before activating the alignment.

For several regions that each need their own shifts, see [Pattern alignment](patterns.md).

Alternatively, use the **Drag-shift** drag mode in the main toolbar — drag any trace left or right to manually shift it one sample at a time.

Once alignment is applied (either method), the stored shifts are available to all SCA tools. Every SCA dialog shows an **"Apply last alignment shifts"** checkbox (pre-ticked when shifts are available) that locks the trace/sample range to the aligned values and applies per-trace shifts during analysis. Alignment state belongs to the file: it survives Reload Traces with a different range and is only reset when the file is opened again. To drop it by hand, click **Clear Alignment** in the side panel's *Alignment & View* box (undoable with Ctrl+Z).
