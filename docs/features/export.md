# Export (TRS / NPY / NPZ)

**File → Export → TRS… / Traces as NPY… / Traces as NPZ…**

The export dialog lists the pipeline stages, alignment setting, and output
size before you choose a filename. It uses those settings to write the
selected trace range to a new file.

- **Apply active trace alignment** starts on when the dataset has stored
  whole-trace or tiled shifts. The export shifts samples before applying the
  pipeline and skips traces without a usable shift. With alignment off, the
  pipeline still applies to the selected source traces.
- Aligned exports pad shifted edges with zeros or crop to the range all
  selected aligned traces can fill. Tiled alignment exports one selected
  tile. The dialog shows the edge handling and skipped trace count.
- **Export TRS** preserves the source sample coding. Integer samples are
  rounded and clamped to range, and the export says how many were clamped.
  NPY and NPZ export samples as `float32`.
- TRS and NPY are written one trace at a time, so they need memory for one
  trace only. NPZ builds the archive in memory and asks first when it is
  large.
- Every format (these and the ones modules add, such as CSV) goes through
  the same export. A cancelled or failed export leaves no file behind, and
  an existing file of that name stays as it was.

**Dataset (NPZ)** applies the pipeline to unshifted samples and can add
named label arrays. See [Dataset export](export-dataset.md).
