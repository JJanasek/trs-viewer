#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

enum class SampleType {
    INT8,
    INT16,
    INT32,
    FLOAT32,
};

// Parameter types of TRS v2 headers (as Riscure's trsfile writes them): the
// low nibble is the size of one element in bytes.
namespace TrsParamType {
    constexpr uint8_t BYTE   = 0x01;   // int8 (shown as unsigned / hex)
    constexpr uint8_t SHORT  = 0x02;
    constexpr uint8_t INT    = 0x04;
    constexpr uint8_t LONG   = 0x08;
    constexpr uint8_t FLOAT  = 0x14;
    constexpr uint8_t DOUBLE = 0x18;
    constexpr uint8_t STRING = 0x20;   // UTF-8, one element per byte
    constexpr uint8_t BOOL   = 0x31;
}
int         trsParamElemSize(uint8_t type);    // bytes per element (1 if unknown)
const char* trsParamTypeName(uint8_t type);    // "byte", "double", … ("?" if unknown)
// A parameter value as text: numbers (comma-separated for arrays), byte
// arrays as hex, strings as text, bools as true/false.
std::string formatTrsParam(uint8_t type, const uint8_t* value, size_t n_bytes);

// Describes one named per-trace parameter stored in the trace data section
// (TRACE_PARAMETER_DEFINITIONS, tag 0x77).
struct TrsTraceParam {
    uint16_t offset = 0;   // byte offset within per-trace data block
    uint16_t length = 0;   // byte length of the parameter value (count × element size)
    uint8_t  type   = 0;   // TrsParamType
    uint16_t count  = 1;   // number of elements
    bool     is_unsigned = false;   // from a NumPy u1/u2/u4/u8 label (TRS itself has no unsigned types)
    bool operator==(const TrsTraceParam& o) const {
        return offset == o.offset && length == o.length && type == o.type && count == o.count
            && is_unsigned == o.is_unsigned;
    }
};

// One trace-set parameter (TRACE_SET_PARAMETERS, tag 0x76): metadata for the
// whole set, e.g. the scope settings, sample rate, keys or firmware version.
struct TrsSetParam {
    std::string          name;
    uint8_t              type  = 0;   // TrsParamType
    uint16_t             count = 0;   // number of elements
    std::vector<uint8_t> value;       // count × element size bytes, little-endian
};

struct TrsHeader {
    int32_t    num_traces  = 0;
    int32_t    num_samples = 0;
    SampleType sample_type = SampleType::FLOAT32;
    int        sample_size = 4;    // bytes per sample
    int16_t    data_length = 0;    // extra data bytes per trace (e.g. plaintext/key)
    uint8_t    title_space = 0;    // bytes of title per trace
    float      scale_x     = 1.0f;
    float      scale_y     = 1.0f;
    std::string global_title;
    std::string description;
    std::string label_x;
    std::string label_y;
    // Named per-trace parameters defined by TRACE_PARAMETER_DEFINITIONS (tag 0x77)
    std::map<std::string, TrsTraceParam> param_map;
    int trs_version = 1;                       // TRS_VERSION (tag 0x4F), 1 if absent
    std::vector<TrsSetParam> set_params;       // TRACE_SET_PARAMETERS (tag 0x76), in file order
    // The two parameter tags' values as stored, so a copy of the set (Export
    // TRS) can carry them over unchanged.
    std::vector<uint8_t> raw_param_defs, raw_set_params;
};

// Memory-mapped, lazy-access reader for Riscure TRS trace set files.
// Never loads more than one small chunk into RAM at a time.
class TrsFile {
public:
    TrsFile();
    ~TrsFile();

    TrsFile(const TrsFile&)            = delete;
    TrsFile& operator=(const TrsFile&) = delete;

    // A file cut off mid-trace (e.g. a capture that died) opens with its
    // complete traces only; openNotes() then says so.
    bool open(const std::string& path, std::string& error);
    // Several TRS files read as one trace set: the traces of the first file,
    // then of the second, and so on, each file memory-mapped as with open().
    // They must agree on what combineMismatch() checks. The header is the
    // first file's, with num_traces the total. path() is `list_path` if
    // given (the .trslist they came from), else the first file's.
    // open_part opens each file (default: open(), TRS only).
    using PartOpener = bool (*)(TrsFile&, const std::string&, std::string&);
    bool openCombined(const std::vector<std::string>& paths, std::string& error,
                      const std::string& list_path = {}, PartOpener open_part = nullptr);
    // Memory-maps a plain 2-D float32 (.npy) trace matrix directly — no full-file
    // read and no in-RAM copy, so files far larger than available RAM work fine.
    bool openNpy(const std::string& path, std::string& error);
    // Gives a matrix opened with openNpy() its per-trace data, kept in memory
    // (data_bytes[ti*data_length+bi]) while the samples stay mapped. For right
    // after opening, before anything else reads the file.
    void attachData(const uint8_t* data_bytes, int16_t data_length,
                    const std::map<std::string, TrsTraceParam>& params);
    // The data bytes are in memory (in every file of a combined set), so
    // reading all of them is instant.
    bool dataInMemory() const;
    void addNote(const std::string& note);
    // Load an in-memory float32 trace matrix (row-major: samples[ti*n_samples+si]).
    // Optionally supply data_bytes[ti*data_length+bi] for per-trace auxiliary data.
    // After this call all SCA / xcorr code works on the in-memory data transparently.
    bool openFromArray(const float* samples, int32_t n_traces, int32_t n_samples,
                       const std::string& display_name = "memory",
                       const uint8_t* data_bytes = nullptr, int16_t data_length = 0);
    void close();

    bool isOpen() const { return mmap_ptr_ != nullptr || !mem_samples_.empty() || !parts_.empty(); }
    const TrsHeader& header() const { return header_; }
    const std::string& path() const { return path_; }
    // Also what Export TRS writes, so the names survive an export.
    void setParamMap(const std::map<std::string, TrsTraceParam>& pm);
    // Anything worth telling the user after opening (cut-off files, files
    // with a different scale); empty if nothing.
    const std::string& openNotes() const { return notes_; }

    // The files of a combined set (empty for a single file).
    struct Part {
        std::string path;
        int32_t     first_trace = 0;   // global index of its first trace
        int32_t     num_traces  = 0;
    };
    std::vector<Part> parts() const;
    // Index into parts() of the file holding global trace trace_idx (-1 if none).
    int partOf(int32_t trace_idx) const;

    // Read `count` samples starting at `sample_offset` from trace `trace_idx`.
    // Converts to float32 regardless of on-disk format.
    // Returns the number of samples actually read (may be less at trace end).
    int64_t readSamples(int32_t trace_idx, int64_t sample_offset,
                        int64_t count, float* buf) const;

    // Convenience: read a single sample.
    float readSample(int32_t trace_idx, int64_t sample_idx) const;

    // Read the auxiliary data bytes for a trace (e.g. input/key bytes).
    std::vector<uint8_t> readData(int32_t trace_idx) const;

    // Optional: warms the page cache by touching the memory-mapped file
    // sequentially in chunks, so later random-access reads (panning,
    // analysis) don't stall on disk I/O one page at a time. Purely an
    // optimisation — skipping or cancelling it just defers those page
    // faults to whenever each page is first touched. No-op in in-memory
    // mode (openFromArray). progress(bytes_done, bytes_total) is called
    // between chunks; return false to stop early.
    void prefetch(const std::function<bool(int64_t, int64_t)>& progress) const;

    // Hint that samples [sample_offset, sample_offset + count) of a trace
    // (and its data bytes) will be read soon: starts reading them into the
    // page cache in the background (madvise MADV_WILLNEED). The mapping is
    // MADV_RANDOM, so without this a cold read faults in one 4 KB page at a
    // time. No-op in in-memory mode or for an out-of-range request.
    void willNeed(int32_t trace_idx, int64_t sample_offset, int64_t count) const;

private:
    // Opens and maps path (closing what was open); false, with error set, when
    // it fails or the file is smaller than min_size (message too_small).
    bool mapFile(const std::string& path, size_t min_size, const char* too_small, std::string& error);
    bool    parseHeader(const uint8_t* data, size_t size, std::string& error);
    // Combined mode: the part holding global trace_idx and the trace's index
    // in it; nullptr if out of range.
    const TrsFile* locate(int32_t trace_idx, int32_t& local) const;
    int64_t traceByteOffset(int32_t trace_idx) const;
    // Data bytes stored before each trace's samples in the mapped file (none
    // when they were attached instead).
    int64_t dataBytesInFile() const { return mem_data_.empty() ? header_.data_length : 0; }

    void*       mmap_ptr_           = nullptr;
    size_t      mmap_size_          = 0;
    int         fd_                 = -1;
    TrsHeader   header_;
    int64_t     trace_block_offset_ = 0;
    int64_t     bytes_per_trace_    = 0;
    std::string path_;

    // In-memory mode (set by openFromArray)
    std::vector<float>   mem_samples_;   // n_traces × n_samples, row-major
    std::vector<uint8_t> mem_data_;      // n_traces × data_length, row-major

    // Combined mode (set by openCombined): reads go to parts_[k], which
    // holds global traces [part_first_[k], part_first_[k + 1]).
    std::vector<std::unique_ptr<TrsFile>> parts_;
    std::vector<int32_t>                  part_first_;

    std::string notes_;
};

// Why a file with header `h` can't be read as one trace set together with a
// file with header `first` (a short reason), or "" if it can: the samples
// per trace, sample coding, data bytes per trace and named parameters must
// match.
std::string combineMismatch(const TrsHeader& first, const TrsHeader& h);

// What to call a trace file to the user. Captures are often <name>/traces.npy,
// all alike but for their folder, so a .npy or .npz keeps it: "<name>/traces.npy".
std::string traceFileName(const std::string& path);

// A trace list (.trslist): the files of a combined set, one path per line,
// relative to the list's own folder or absolute; blank lines and lines
// starting with '#' are ignored. writeTraceList() stores paths relative to
// the list where it can, so the folder can be moved as a whole.
bool readTraceList(const std::string& list_path, std::vector<std::string>& paths,
                   std::string& error);
bool writeTraceList(const std::string& list_path, const std::vector<std::string>& paths,
                    std::string& error);
