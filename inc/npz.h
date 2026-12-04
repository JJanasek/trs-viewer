#pragma once
// NumPy .npz archives, and the per-trace labels kept in them. A capture often
// stores its traces as a plain traces.npy with the labels (key, nonce, status,
// ...) in a labels.npz beside it; packTraceLabels() turns those arrays into
// the per-trace data block a TRS file would hold, so every analysis that reads
// data bytes works on them.

#include "npy.h"
#include "trs_file.h"

#include <QSaveFile>
#include <QString>
#include <QStringList>

#include <cstdint>

#include <map>
#include <string>
#include <utility>
#include <vector>

// Writes entries (name, raw bytes) uncompressed. Plain ZIP, no ZIP64: refuses
// archives of 4 GiB or more.
bool saveNpz(const QString& path,
             const std::vector<std::pair<std::string, std::vector<uint8_t>>>& entries,
             QString& err);

// The same archive written entry by entry, each entry's bytes streamed to the
// file as they come, so none is held in memory. An entry's size is given up
// front (an .npy's header plus its payload). Written beside the target and
// renamed over it by commit(); destroyed before, it leaves an existing file
// as it was.
//
//     NpzStream z(path);
//     z.open(err) && z.beginEntry("traces.npy", size, err)
//         && z.append(p, n, err) /* ...until size bytes */ && z.endEntry(err)
//         && z.commit(err);
class NpzStream {
public:
    explicit NpzStream(const QString& path);
    bool open(QString& err);
    bool beginEntry(const std::string& name, uint64_t size, QString& err);
    bool append(const void* p, size_t n, QString& err);
    bool endEntry(QString& err);
    bool commit(QString& err);

    // The archive's size for entries (name, size), and whether it stays
    // under the 4 GiB plain ZIP holds (err says why not).
    static uint64_t archiveBytes(const std::vector<std::pair<std::string, uint64_t>>& entries);
    static bool fits(const std::vector<std::pair<std::string, uint64_t>>& entries, QString& err);

private:
    struct Entry { std::string name; uint32_t crc, size, offset; };
    bool put(const void* p, size_t n);
    bool failed(QString& err);

    QSaveFile file_;
    QString path_;
    std::vector<Entry> entries_;
    uint64_t offset_ = 0, written_ = 0;
    unsigned long crc_ = 0;
    bool in_entry_ = false, ok_ = true;
};

// The archive's entries as raw bytes, named as stored. STORE and DEFLATE.
bool loadNpz(const QString& path,
             std::map<std::string, std::vector<uint8_t>>& entries,
             QString& err);

// An .npy entry, not converted: its header (npy.h) and its data. If the dtype
// isn't supported parseNpyArray() returns false, but shape is still filled in
// when it could be read.
struct NpyArray : NpyHeader {
    std::vector<uint8_t> payload;
};
// Fails if the payload is shorter than the shape says.
bool parseNpyArray(const std::vector<uint8_t>& buf, NpyArray& out, QString& err);

// Element i (in storage order) of a parsed array, as its dtype means it:
// unsigned stays unsigned, floats are converted.
inline double npyElementAsDouble(const NpyArray& a, int64_t i) {
    return npyValueAsDouble(a, a.payload.data() + i * a.elem_size);
}
inline int64_t npyElementAsInt64(const NpyArray& a, int64_t i) {
    return npyValueAsInt64(a, a.payload.data() + i * a.elem_size);
}

struct TraceLabels {
    std::vector<uint8_t> data;       // n_traces × data_length, row-major
    int16_t data_length = 0;
    std::map<std::string, TrsTraceParam> params;
    // Arrays with a row per trace that couldn't be used (strings, big-endian,
    // Fortran order, too long for a trace's data block).
    std::vector<std::string> unusable;
};

// Packs every array in `entries` (except skip_entry) whose first dimension is
// n_traces, each under its own name, the rest of its dimensions flattened.
// Scalars and arrays of any other length are not labels and are left out.
//
// One matrix named data, labels, textin or plaintext comes first, so its
// columns are data bytes 0, 1, ... with one byte per element whatever its
// dtype (the low byte) — files made for byte-indexed tools expect that.
void packTraceLabels(const std::map<std::string, std::vector<uint8_t>>& entries,
                     int64_t n_traces, const std::string& skip_entry, TraceLabels& out);

// An .npy array (any supported dtype, C order, at least 1-D) as a flat
// float32 vector + shape.
bool parseNpyBytes(const std::vector<uint8_t>& buf, std::vector<float>& data,
                   std::vector<int64_t>& shape, QString& err);
// The same from an .npy file.
bool loadNpyFile(const QString& path, std::vector<float>& data, std::vector<int64_t>& shape,
                 QString& err);
// Writes an .npy file (C order) atomically: an existing file is kept if
// writing fails.
bool saveNpy(const QString& path, const std::string& dtype, const std::vector<int64_t>& shape,
             const void* data, size_t data_bytes, QString& err);
inline bool saveNpy(const QString& path, const std::vector<float>& v, QString& err) {
    return saveNpy(path, "<f4", {static_cast<int64_t>(v.size())}, v.data(), v.size() * sizeof(float), err);
}

// Loads an .npz whole as a trace set: the entry named traces, or the first 2-D
// array, with the other per-trace arrays as labels.
bool openNpzTraces(TrsFile& f, const std::string& path, std::string& error);

// Reads the labels archive beside an opened .npy into its per-trace data.
// note: what was found. problem: why an archive that exists wasn't used.
void attachLabelsNextTo(TrsFile& f, const QString& npy_path, QString& note, QString& problem);

// Any kind of trace file: .npy with its labels, .npz, a format a module
// registered (file_format.h), or TRS. For a .npy,
// labels that couldn't be used are a note on the file. A TrsFile::PartOpener.
bool openTraceFile(TrsFile& f, const std::string& path, std::string& error);

// The trace files of a capture folder: its traces.npy or traces.npz if it has
// one, otherwise its .trs and .npy files and the .npz files that aren't labels.
// A folder with none of those: the same for each folder directly inside it.
QStringList traceFilesInFolder(const QString& folder);

// The labels archive beside a trace matrix "<dir>/<stem>.npy": the first of
// <stem>_labels.npz, <stem>-labels.npz, <stem>.labels.npz, <stem>.npz and
// labels.npz that exists. Empty if there is none.
QString findLabelsNextTo(const QString& npy_path);
