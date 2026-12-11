# Correlation Power Analysis (CPA)

**Analyze → CPA…**

CPA correlates a leakage model, row by row, with every sample of the traces
and ranks the rows. A row is a byte or bit of the per-trace data, or one key
guess of it.

**How it runs.** The model's value for every row and trace is computed
first, in the foreground; this step is short. The correlation then runs in
the background like the other analyses, with progress and Cancel in the
jobs panel. It goes through the samples in blocks: each trace's block is
read once for all rows, so the range can be as long as the traces, even
62.5M samples. The full trace matrix is never held in memory.

**Configuration:**
- Trace range and sample range. **Draw on plot →** switches the main plot to
  select mode: drag the region to analyse and it fills in *First sample* and
  *Count* (the dialog stays open meanwhile).
- **Alignment** — apply stored alignment shifts. Ticking it fills in the
  aligned traces and samples as a starting point; both ranges stay editable,
  so you can run on any part of the aligned set (each trace uses its own
  shift). Traces the alignment doesn't cover, or marks as discarded, are left
  out.

**Leakage**, in three steps:

1. **Data:** which per-trace data to use. A file with named labels
   ([`.npy` with `labels.npz`](npy-npz.md), TRS v2 parameters) lists them;
   picking one fills in its **offset** and **length**. **Data bytes** takes
   any bytes by offset and length, for a file without labels (plaintext and
   ciphertext are just bytes too: offset 0 or 16, length 16).
2. **Use:** bytes **from**–**to** of that data (from 0), and what of each:
   - *value of each byte*: one row per byte;
   - *Hamming weight of each byte*: one row per byte;
   - *each bit*: one row per bit; **bits** picks which (`5`, `0:4` for bits
     0–3, empty for all 8; 0 = least significant);
   - *Hamming weight of all of them*: one row, the weight of the chosen bits
     of all the bytes together.
3. **Key guess:**
   - *none*: correlate the data itself, to see where it leaks (a key, a
     nonce, a scalar's bits);
   - *data ⊕ k* or *AES S-box(data ⊕ k)*: 256 rows per byte (or bit), one
     per key k, with the value, weight or bit taken of the result. The right
     key correlates best.

**Rows** under it shows how many rows that makes and their names. Rows are
named after the data: a label's bits as POI and trs-cli name them
(`lam.b61` = bit 61 of `lam`), bytes as `lam[3]` or `data[20]`, key guesses
as `HW S(data[0]⊕k) k=0x2B`. At most 65536 rows.

The model runs as it is, in C++, without Python. **Edit as Python first**
opens the model editor with the same model written as Python, to change it
or load a saved one before running (the rows are then numbered, not named,
since the code may mean something else by then).

The result's sample numbers (hover, *Top candidates*) are raw sample
positions when the pipeline keeps them; with a resampling pipeline they are
indices of the pipeline's output from *First sample* on.

**Leakage model editor** (with **Edit as Python first**):
- Python code editor with syntax highlighting, starting from the dialog's model
- **Test Model** — runs the model against the loaded trace data and shows the output; CPA can only be launched after a successful test
- **Load / Save** — import or export `.py` model files
- **Model library** — persistent library at `~/.local/share/trs-viewer/models/`; use the **Library** drop-down to load saved models, **Save to library…** to store new ones

Model function signature:
```python
def get_leakages(plaintexts, ciphertexts, key_guess):
    """
    plaintexts  — uint8 array, shape (n_traces, data_length): all the trace's data bytes
    ciphertexts — uint8 array, shape (n_traces, 0): unused
    key_guess   — the row (0 .. rows-1)
    returns     — float32 array, shape (n_traces,)
    """
```

**Result tab** (a tab of its own, like every result; **Show corr traces** opens the curves as a plot tab):
- Heatmap of the M × N_samples correlation matrix, when every guess's curve
  fits in memory.
- On a long range they may not fit: 256 guesses × 62.5M samples would be
  64 GB. CPA then keeps the curves of the **10 strongest rows** only and
  shows them as curves. A note says so, and the table still ranks every row.
- **Top candidates** table — ranked by peak |r|: the row's name (or its number, and the hex byte up to 256 rows), the peak correlation and its sample
