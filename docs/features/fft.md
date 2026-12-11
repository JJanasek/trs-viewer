# FFT Spectrum

**Analyze → FFT Spectrum…**

The one-sided spectrum of a range of traces and samples.

| Setting | Options |
|---|---|
| **Spectrum of** | The average trace (one FFT) · Each trace, spectra averaged |
| **Apply last alignment shifts** | Average the traces as aligned (average trace only) |
| **Window function** | None (rectangular) · Hann · Hamming · Blackman |
| **Output** | Magnitude · Magnitude (dB), the default · Phase (rad) |
| **Min/max envelope** | Overlay the per-bin minimum and maximum (each trace only) |

**The average trace** averages the traces first and takes one FFT, so it
is fast even on long traces. Noise that differs from trace to trace averages
out, and what is left is what every trace has in common: the operation
itself and lines locked to the trigger. Align the traces first, or a
jittered operation smears out.

**Each trace** takes one FFT per trace and averages the spectra. It is
slower, but it also shows lines that are not locked to the trigger, such as
a radio carrier or a switching converter, which average out of the average
trace. Use it to look for interference.

The spectrum opens as a tab in the main window, like the t-test and other
results: every plot tool works on it, **Tile Tabs** puts it next to another
result (e.g. *Leakage vs Frequency*, to see which lines carry leakage), and
its toolbar has **Detect spectral lines…**, **Remove frequencies…**,
**Spectra as traces…**, **Export .npy…** and **Export Figure…**. The tools'
windows belong to the tab and close with it.

## Spectra as traces

**Spectra as traces…** saves each trace of the spectrum's range as its own
magnitude spectrum of the chosen samples, in a new TRS file, and opens it as
a trace tab. The data bytes and labels come along, so CPA, the t-test, SNR,
Points of Interest and the rest run on it as on any capture, with frequency
bins in place of samples: they show which frequencies of that region leak.

- The same traces, sample range, pipeline and window function as the
  spectrum; with **The average trace** and its alignment, the traces are
  read as aligned.
- One FFT per trace over the range's own length: **Zero-pad** and the
  **Output** choice (dB, phase) only apply to the spectrum shown; the file
  holds linear magnitudes, as the *FFT Magnitude* pipeline stage makes them.
- Samples are written as float32, whatever the capture's coding: spectra
  don't fit int8 or int16 samples.
- The file has `traces × (samples / 2 + 1) × 4` bytes of samples.

The *FFT Magnitude* pipeline stage does the same without a file, over the
whole trace (or over each analysis's own sample range); the file is the way
to fix the region once and work on its spectra like on any other traces.

## Remove frequencies

**Remove frequencies…** on the spectrum's toolbar takes bands out of the
signal and shows the result in time:

1. Pick the bands. Press **Draw on spectrum →** and drag across each line
   (zoom in first for a narrow one), or type a centre and a width and press
   **Add**. The bands are marked on the spectrum.
2. Choose what to show: **the average trace** the spectrum was made from,
   or **one trace** by number.
3. **Show inverse FFT** opens a tab with the signal before (grey) and
   without the bands (blue).
4. **Add to pipeline…** adds a *Spectral Excise* step with the same bands to
   the trace file's pipeline. You can check them first, and then the main
   view and every analysis use the traces without them.

A removed band is not set to zero: it is filled with the level of the
spectrum either side of it, as the *Spectral Excise* step does. The noise
floor stays where it was and the result doesn't ring. The offset (0 Hz) is
never touched.

Unlike the *FFT Magnitude* pipeline transform, or **Spectra as traces**, which give
traces in the frequency domain for the other analyses, Remove frequencies changes the signal
in time.
