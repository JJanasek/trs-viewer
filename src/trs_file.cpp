#include "trs_file.h"

#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <climits>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>

// Riscure TRS header tag IDs (single-byte, value range 0x41–0x5F)
namespace TrsTag {
    constexpr uint8_t NUMBER_TRACES  = 0x41;
    constexpr uint8_t NUMBER_SAMPLES = 0x42;
    constexpr uint8_t SAMPLE_CODING  = 0x43;
    constexpr uint8_t DATA_LENGTH    = 0x44;
    constexpr uint8_t TITLE_SPACE    = 0x45;
    constexpr uint8_t GLOBAL_TITLE   = 0x46;
    constexpr uint8_t DESCRIPTION    = 0x47;
    constexpr uint8_t LABEL_X        = 0x49;
    constexpr uint8_t LABEL_Y        = 0x4A;
    constexpr uint8_t SCALE_X              = 0x4B;
    constexpr uint8_t SCALE_Y              = 0x4C;
    constexpr uint8_t TRS_VERSION          = 0x4F;
    constexpr uint8_t TRACE_SET_PARAMETERS = 0x76;  // named metadata of the whole set
    constexpr uint8_t TRACE_PARAMETER_MAP = 0x77;  // named per-trace parameter definitions
    constexpr uint8_t TRACE_BLOCK         = 0x5F;  // end-of-header sentinel
}

int trsParamElemSize(uint8_t type) {
    const int n = type & 0x0F;
    return n > 0 ? n : 1;
}

const char* trsParamTypeName(uint8_t type) {
    switch (type) {
    case TrsParamType::BYTE:   return "byte";
    case TrsParamType::SHORT:  return "short";
    case TrsParamType::INT:    return "int";
    case TrsParamType::LONG:   return "long";
    case TrsParamType::FLOAT:  return "float";
    case TrsParamType::DOUBLE: return "double";
    case TrsParamType::STRING: return "string";
    case TrsParamType::BOOL:   return "bool";
    }
    return "?";
}

std::string formatTrsParam(uint8_t type, const uint8_t* v, size_t n_bytes) {
    if (type == TrsParamType::STRING) {
        std::string s(reinterpret_cast<const char*>(v), n_bytes);
        while (!s.empty() && s.back() == '\0') s.pop_back();   // fixed-width, zero-padded
        return s;
    }
    const size_t es = static_cast<size_t>(trsParamElemSize(type));
    const size_t n  = n_bytes / es;
    static const char* hex = "0123456789abcdef";
    if (type == TrsParamType::BYTE && n != 1) {   // byte arrays (keys, messages): hex
        std::string s;
        for (size_t i = 0; i < n_bytes; i++) { s += hex[v[i] >> 4]; s += hex[v[i] & 15]; }
        return s;
    }
    std::string out;
    char buf[64];
    for (size_t i = 0; i < n; i++) {
        const uint8_t* e = v + i * es;
        uint64_t u = 0;
        for (size_t b = 0; b < std::min<size_t>(es, 8); b++) u |= static_cast<uint64_t>(e[b]) << (8 * b);
        switch (type) {
        case TrsParamType::BYTE:  std::snprintf(buf, sizeof buf, "%u", static_cast<unsigned>(e[0])); break;
        case TrsParamType::BOOL:  std::snprintf(buf, sizeof buf, "%s", e[0] ? "true" : "false"); break;
        case TrsParamType::SHORT: std::snprintf(buf, sizeof buf, "%d", static_cast<int16_t>(u)); break;
        case TrsParamType::INT:   std::snprintf(buf, sizeof buf, "%d", static_cast<int32_t>(u)); break;
        case TrsParamType::LONG:  std::snprintf(buf, sizeof buf, "%lld", static_cast<long long>(u)); break;
        case TrsParamType::FLOAT: {
            float f; const uint32_t w = static_cast<uint32_t>(u); std::memcpy(&f, &w, 4);
            std::snprintf(buf, sizeof buf, "%.7g", static_cast<double>(f)); break;
        }
        case TrsParamType::DOUBLE: {
            double d; std::memcpy(&d, &u, 8);
            std::snprintf(buf, sizeof buf, "%.15g", d); break;
        }
        default: {   // unknown type: raw bytes
            std::string s;
            for (size_t b = 0; b < es; b++) { s += hex[e[b] >> 4]; s += hex[e[b] & 15]; }
            std::snprintf(buf, sizeof buf, "%s", s.c_str());
        }
        }
        if (i) out += ", ";
        out += buf;
    }
    return out;
}

TrsFile::TrsFile()  = default;
TrsFile::~TrsFile() { close(); }

void TrsFile::close() {
    if (mmap_ptr_) {
        munmap(mmap_ptr_, mmap_size_);
        mmap_ptr_ = nullptr;
    }
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    header_              = TrsHeader{};
    trace_block_offset_  = 0;
    bytes_per_trace_     = 0;
    mem_samples_.clear();
    mem_data_.clear();
    parts_.clear();
    part_first_.clear();
    notes_.clear();
}

bool TrsFile::openFromArray(const float* samples, int32_t n_traces, int32_t n_samples,
                             const std::string& display_name,
                             const uint8_t* data_bytes, int16_t data_length)
{
    close();
    path_                  = display_name;
    header_.num_traces     = n_traces;
    header_.num_samples    = n_samples;
    header_.sample_type    = SampleType::FLOAT32;
    header_.sample_size    = 4;
    header_.data_length    = data_length;

    const size_t ns = static_cast<size_t>(n_traces) * static_cast<size_t>(n_samples);
    mem_samples_.assign(samples, samples + ns);

    if (data_bytes && data_length > 0) {
        const size_t nd = static_cast<size_t>(n_traces) * static_cast<size_t>(data_length);
        mem_data_.assign(data_bytes, data_bytes + nd);
    }
    return true;
}

bool TrsFile::openFromArray(std::vector<float>&& samples, int32_t n_traces, int32_t n_samples,
                             const std::string& display_name)
{
    if (samples.size() != static_cast<size_t>(n_traces) * static_cast<size_t>(n_samples)) return false;
    close();
    path_               = display_name;
    header_.num_traces  = n_traces;
    header_.num_samples = n_samples;
    header_.sample_type = SampleType::FLOAT32;
    header_.sample_size = 4;
    header_.data_length = 0;
    mem_samples_        = std::move(samples);
    return true;
}

bool TrsFile::open(const std::string& path, std::string& error) {
    close();
    path_ = path;

    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        error = "Cannot open file: " + path;
        return false;
    }

    struct stat st;
    if (fstat(fd_, &st) != 0) {
        error = "Cannot stat file";
        ::close(fd_); fd_ = -1;
        return false;
    }

    mmap_size_ = static_cast<size_t>(st.st_size);
    if (mmap_size_ == 0) {
        error = "File is empty";
        ::close(fd_); fd_ = -1;
        return false;
    }

    // Deliberately lazy (no MAP_POPULATE): pre-faulting the whole mapping
    // here would block this call — and the caller's UI thread — for as long
    // as it takes to read the entire file from disk, with no way to show
    // progress or let the user cancel. Pages fault in on demand instead;
    // callers that want the file warmed into cache up front (with visible
    // progress) can call prefetch() explicitly after a successful open.
    mmap_ptr_ = mmap(nullptr, mmap_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (mmap_ptr_ == MAP_FAILED) {
        error = "mmap failed";
        mmap_ptr_ = nullptr;
        ::close(fd_); fd_ = -1;
        return false;
    }

    // Sequential hint for header parsing; switch to random after
    madvise(mmap_ptr_, mmap_size_, MADV_SEQUENTIAL);

    bool ok = parseHeader(static_cast<const uint8_t*>(mmap_ptr_), mmap_size_, error);

    if (ok) {
        madvise(mmap_ptr_, mmap_size_, MADV_RANDOM);
        // A capture that stopped early can leave the header promising more
        // traces than the file holds (or 0, if it was never updated): keep
        // the complete ones.
        const int64_t body = static_cast<int64_t>(mmap_size_) - trace_block_offset_;
        const int64_t complete = std::min<int64_t>(INT32_MAX, std::max<int64_t>(0, body) / bytes_per_trace_);
        if (header_.num_traces > complete || (header_.num_traces <= 0 && complete > 0)) {
            notes_ = header_.num_traces > complete
                ? "Cut off after " + std::to_string(complete) + " of " + std::to_string(header_.num_traces)
                  + " traces; the complete ones are used."
                : "No trace count in the header; its " + std::to_string(complete)
                  + " complete traces are used.";
            header_.num_traces = static_cast<int32_t>(complete);
        }
    }
    return ok;
}

std::string combineMismatch(const TrsHeader& first, const TrsHeader& h) {
    auto coding = [](const TrsHeader& x) {
        switch (x.sample_type) {
        case SampleType::INT8:    return std::string("int8");
        case SampleType::INT16:   return std::string("int16");
        case SampleType::INT32:   return std::string("int32");
        case SampleType::FLOAT32: return std::string("float32");
        }
        return std::string("?");
    };
    if (h.num_samples != first.num_samples)
        return std::to_string(h.num_samples) + " samples per trace (first file: "
             + std::to_string(first.num_samples) + ")";
    if (h.sample_type != first.sample_type)
        return coding(h) + " samples (first file: " + coding(first) + ")";
    if (h.data_length != first.data_length)
        return std::to_string(h.data_length) + " data bytes per trace (first file: "
             + std::to_string(first.data_length) + ")";
    if (h.param_map != first.param_map)
        return "different trace parameters than the first file";
    return {};
}

bool TrsFile::openCombined(const std::vector<std::string>& paths, std::string& error,
                           const std::string& list_path, PartOpener open_part) {
    close();
    if (paths.empty()) { error = "No files to combine."; return false; }
    std::vector<std::string> notes;
    int64_t total = 0;
    for (const std::string& p : paths) {
        auto part = std::make_unique<TrsFile>();
        std::string e;
        const std::string name = traceFileName(p);
        if (!(open_part ? open_part(*part, p, e) : part->open(p, e))) {
            close();
            error = name + ": " + e;
            return false;
        }
        if (!parts_.empty()) {
            const std::string why = combineMismatch(parts_.front()->header(), part->header());
            if (!why.empty()) { close(); error = name + ": " + why + "."; return false; }
            const TrsHeader& f = parts_.front()->header();
            if (part->header().scale_x != f.scale_x || part->header().scale_y != f.scale_y)
                notes.push_back(name + ": a different time or value scale than the first file; "
                                "the first file's is used.");
        }
        if (!part->openNotes().empty()) notes.push_back(name + ": " + part->openNotes());
        if (part->header().num_traces <= 0) continue;   // nothing to read; not part of the set
        part_first_.push_back(static_cast<int32_t>(total));
        total += part->header().num_traces;
        if (total > INT32_MAX) { close(); error = "Too many traces in total (at most 2^31)."; return false; }
        parts_.push_back(std::move(part));
    }
    if (parts_.empty()) { close(); error = "None of the files holds a complete trace."; return false; }
    header_            = parts_.front()->header();
    header_.num_traces = static_cast<int32_t>(total);
    path_              = list_path.empty() ? parts_.front()->path() : list_path;
    for (size_t i = 0; i < notes.size(); i++) notes_ += (i ? "\n" : "") + notes[i];
    return true;
}

std::vector<TrsFile::Part> TrsFile::parts() const {
    std::vector<Part> out;
    for (size_t k = 0; k < parts_.size(); k++)
        out.push_back({parts_[k]->path(), part_first_[k], parts_[k]->header().num_traces});
    return out;
}

int TrsFile::partOf(int32_t trace_idx) const {
    if (parts_.empty() || trace_idx < 0 || trace_idx >= header_.num_traces) return -1;
    return static_cast<int>(std::upper_bound(part_first_.begin(), part_first_.end(), trace_idx)
                            - part_first_.begin()) - 1;
}

const TrsFile* TrsFile::locate(int32_t trace_idx, int32_t& local) const {
    const int k = partOf(trace_idx);
    if (k < 0) return nullptr;
    local = trace_idx - part_first_[static_cast<size_t>(k)];
    return parts_[static_cast<size_t>(k)].get();
}

bool readTraceList(const std::string& list_path, std::vector<std::string>& paths,
                   std::string& error) {
    namespace fs = std::filesystem;
    std::ifstream in(list_path);
    if (!in) { error = "Cannot read " + list_path; return false; }
    const fs::path dir = fs::path(list_path).parent_path();
    paths.clear();
    std::string line;
    while (std::getline(in, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ' || line.back() == '\t'))
            line.pop_back();
        size_t b = 0;
        while (b < line.size() && (line[b] == ' ' || line[b] == '\t')) b++;
        line.erase(0, b);
        if (line.empty() || line[0] == '#') continue;
        fs::path p(line);
        if (p.is_relative()) p = dir / p;
        paths.push_back(p.lexically_normal().string());
    }
    if (paths.empty()) { error = "The list names no files: " + list_path; return false; }
    return true;
}

bool writeTraceList(const std::string& list_path, const std::vector<std::string>& paths,
                    std::string& error) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path dir = fs::absolute(fs::path(list_path), ec).parent_path();
    std::ofstream out(list_path, std::ios::trunc);
    if (!out) { error = "Cannot write " + list_path; return false; }
    out << "# trs-viewer trace list: these files are opened as one trace set, in this order.\n"
           "# Paths are relative to this file's folder (or absolute).\n";
    for (const std::string& p : paths) {
        const fs::path abs = fs::absolute(fs::path(p), ec);
        const fs::path rel = abs.lexically_relative(dir);
        // Relative unless that climbs out of the folder (e.g. another disk).
        const bool use_rel = !rel.empty() && *rel.begin() != "..";
        out << (use_rel ? rel : abs).string() << "\n";
    }
    if (!out) { error = "Cannot write " + list_path; return false; }
    return true;
}

bool TrsFile::openNpy(const std::string& path, std::string& error) {
    close();
    path_ = path;

    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        error = "Cannot open file: " + path;
        return false;
    }

    struct stat st;
    if (fstat(fd_, &st) != 0) {
        error = "Cannot stat file";
        ::close(fd_); fd_ = -1;
        return false;
    }

    mmap_size_ = static_cast<size_t>(st.st_size);
    if (mmap_size_ < 10) {
        error = "File is too small to be a NumPy (.npy) file";
        ::close(fd_); fd_ = -1;
        return false;
    }

    // See open() — lazy mapping on purpose, no MAP_POPULATE.
    mmap_ptr_ = mmap(nullptr, mmap_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (mmap_ptr_ == MAP_FAILED) {
        error = "mmap failed";
        mmap_ptr_ = nullptr;
        ::close(fd_); fd_ = -1;
        return false;
    }

    const auto* base = static_cast<const uint8_t*>(mmap_ptr_);
    madvise(mmap_ptr_, mmap_size_, MADV_SEQUENTIAL);

    if (base[0] != 0x93 || base[1] != 'N' || base[2] != 'U' ||
        base[3] != 'M'  || base[4] != 'P' || base[5] != 'Y') {
        error = "Not a NumPy (.npy) file.";
        close();
        return false;
    }

    uint8_t major = base[6];
    size_t  data_start;
    uint32_t header_len;
    if (major == 1) {
        if (mmap_size_ < 10) { error = "Truncated NPY header."; close(); return false; }
        header_len = static_cast<uint32_t>(base[8]) | (static_cast<uint32_t>(base[9]) << 8);
        data_start = 10;
    } else {
        if (mmap_size_ < 12) { error = "Truncated NPY header."; close(); return false; }
        header_len = static_cast<uint32_t>(base[8])
                   | (static_cast<uint32_t>(base[9])  <<  8)
                   | (static_cast<uint32_t>(base[10]) << 16)
                   | (static_cast<uint32_t>(base[11]) << 24);
        data_start = 12;
    }
    if (data_start + header_len > mmap_size_) {
        error = "Truncated NPY header."; close(); return false;
    }

    std::string hdr(reinterpret_cast<const char*>(base + data_start), header_len);
    data_start += header_len;

    // Reject Fortran-ordered (column-major) arrays explicitly — the read
    // path below assumes C order (row-major, one trace per row); silently
    // reading a transposed file would produce garbage instead of an error.
    if (hdr.find("'fortran_order': True") != std::string::npos ||
        hdr.find("\"fortran_order\": true") != std::string::npos ||
        hdr.find("\"fortran_order\": True") != std::string::npos) {
        error = "Fortran-ordered (column-major) NPY arrays are not supported — "
                "save with the default C order (fortran_order=False).";
        close();
        return false;
    }

    // dtype — same sample codings TRS itself supports (signed int8/16/32,
    // float32), little-endian only. readSamples() below already handles all
    // four via header_.sample_type, shared with the TRS read path.
    auto hasDtype = [&](const char* tok) {
        return hdr.find(std::string("'") + tok + "'") != std::string::npos ||
               hdr.find(std::string("\"") + tok + "\"") != std::string::npos;
    };
    if (hasDtype("<f4")) {
        header_.sample_type = SampleType::FLOAT32; header_.sample_size = 4;
    } else if (hasDtype("<i2")) {
        header_.sample_type = SampleType::INT16; header_.sample_size = 2;
    } else if (hasDtype("<i4")) {
        header_.sample_type = SampleType::INT32; header_.sample_size = 4;
    } else if (hasDtype("<i1") || hasDtype("|i1")) {
        header_.sample_type = SampleType::INT8; header_.sample_size = 1;
    } else {
        error = "Unsupported dtype — expected little-endian int8 ('<i1'/'|i1'), "
                "int16 ('<i2'), int32 ('<i4'), or float32 ('<f4').";
        close();
        return false;
    }

    auto sp = hdr.find("'shape'");
    if (sp == std::string::npos) sp = hdr.find("\"shape\"");
    auto lp = sp == std::string::npos ? std::string::npos : hdr.find('(', sp);
    auto rp = lp == std::string::npos ? std::string::npos : hdr.find(')', lp);
    if (sp == std::string::npos || lp == std::string::npos || rp == std::string::npos) {
        error = "Cannot parse shape."; close(); return false;
    }
    std::string shape_str = hdr.substr(lp + 1, rp - lp - 1);
    std::vector<int64_t> shape;
    size_t pos = 0;
    while (pos < shape_str.size()) {
        while (pos < shape_str.size() &&
               (shape_str[pos] == ' ' || shape_str[pos] == ',')) pos++;
        if (pos >= shape_str.size()) break;
        if (!std::isdigit(static_cast<unsigned char>(shape_str[pos]))) break;
        size_t end = pos;
        while (end < shape_str.size() &&
               std::isdigit(static_cast<unsigned char>(shape_str[end]))) end++;
        shape.push_back(static_cast<int64_t>(std::stoll(shape_str.substr(pos, end - pos))));
        pos = end;
    }
    if (shape.size() != 2) {
        error = "Expected a 2-D array (n_traces x n_samples), got " +
                std::to_string(shape.size()) + "-D.";
        close();
        return false;
    }

    header_.num_traces  = static_cast<int32_t>(shape[0]);
    header_.num_samples = static_cast<int32_t>(shape[1]);
    // sample_type/sample_size already set by the dtype detection above.
    header_.data_length = 0;
    header_.title_space = 0;

    if (header_.num_traces <= 0 || header_.num_samples <= 0) {
        error = "Empty array."; close(); return false;
    }

    trace_block_offset_ = static_cast<int64_t>(data_start);
    bytes_per_trace_    = static_cast<int64_t>(header_.num_samples) * header_.sample_size;

    const int64_t needed = trace_block_offset_
                          + static_cast<int64_t>(header_.num_traces) * bytes_per_trace_;
    if (needed > static_cast<int64_t>(mmap_size_)) {
        error = "File too short for declared shape.";
        close();
        return false;
    }

    madvise(mmap_ptr_, mmap_size_, MADV_RANDOM);
    return true;
}

bool TrsFile::dataInMemory() const {
    if (parts_.empty()) return !mem_data_.empty();
    return std::all_of(parts_.begin(), parts_.end(), [](const auto& p) { return p->dataInMemory(); });
}

void TrsFile::addNote(const std::string& note) {
    if (!note.empty()) notes_ += (notes_.empty() ? "" : "\n") + note;
}

std::string traceFileName(const std::string& path) {
    namespace fs = std::filesystem;
    const fs::path p(path);
    const std::string ext = p.extension().string();
    const std::string folder = p.parent_path().filename().string();
    if ((ext == ".npy" || ext == ".npz") && !folder.empty() && folder != "." && folder != "..")
        return folder + "/" + p.filename().string();
    return p.filename().string();
}

void TrsFile::attachData(const uint8_t* data_bytes, int16_t data_length,
                         const std::map<std::string, TrsTraceParam>& params) {
    if (!data_bytes || data_length <= 0) return;
    header_.data_length = data_length;
    mem_data_.assign(data_bytes, data_bytes + static_cast<size_t>(header_.num_traces)
                                              * static_cast<size_t>(data_length));
    setParamMap(params);
}

void TrsFile::setParamMap(const std::map<std::string, TrsTraceParam>& pm) {
    header_.param_map = pm;
    // TRACE_PARAMETER_DEFINITIONS as parseHeader() reads it
    auto& raw = header_.raw_param_defs;
    raw.clear();
    auto le16 = [&raw](size_t v) {
        raw.push_back(static_cast<uint8_t>(v));
        raw.push_back(static_cast<uint8_t>(v >> 8));
    };
    le16(pm.size());
    for (const auto& [name, p] : pm) {
        le16(name.size());
        raw.insert(raw.end(), name.begin(), name.end());
        raw.push_back(p.type);
        le16(p.count);
        le16(p.offset);
    }
}

bool TrsFile::parseHeader(const uint8_t* data, size_t size, std::string& error) {
    // Helper lambdas for little-endian reads
    auto le16 = [](const uint8_t* p) -> int16_t {
        return static_cast<int16_t>(static_cast<uint16_t>(p[0]) |
                                    (static_cast<uint16_t>(p[1]) << 8));
    };
    auto le32 = [](const uint8_t* p) -> int32_t {
        return static_cast<int32_t>(
            static_cast<uint32_t>(p[0])        |
            (static_cast<uint32_t>(p[1]) << 8) |
            (static_cast<uint32_t>(p[2]) << 16)|
            (static_cast<uint32_t>(p[3]) << 24));
    };
    auto lef32 = [&le32](const uint8_t* p) -> float {
        int32_t bits = le32(p);
        float f; std::memcpy(&f, &bits, 4);
        return f;
    };

    size_t pos = 0;
    while (pos + 2 <= size) {
        uint8_t tag = data[pos++];

        // TRS-format length decoding (resembles BER-TLV but uses little-endian
        // multi-byte lengths, unlike standard BER which is big-endian):
        //   short form: bit 7 = 0  →  length = that byte (0–127)
        //   long  form: bit 7 = 1  →  lower 7 bits = number of following length bytes,
        //               stored little-endian (LSB first)
        uint8_t lb = data[pos++];
        size_t  len;
        if (lb & 0x80) {
            size_t nb = lb & 0x7F;
            if (nb == 0 || nb > 4 || pos + nb > size) {
                error = "Invalid BER-TLV length field in header";
                return false;
            }
            len = 0;
            for (size_t i = 0; i < nb; i++)
                len |= static_cast<size_t>(data[pos++]) << (8 * i);  // little-endian
        } else {
            len = lb;
        }

        if (tag == TrsTag::TRACE_BLOCK) {
            trace_block_offset_ = static_cast<int64_t>(pos);
            break;
        }

        if (pos + len > size) {
            error = "Unexpected end of file inside header TLV";
            return false;
        }
        const uint8_t* v = data + pos;

        switch (tag) {
        case TrsTag::NUMBER_TRACES:
            if (len >= 4) header_.num_traces = le32(v);
            break;
        case TrsTag::NUMBER_SAMPLES:
            if (len >= 4) header_.num_samples = le32(v);
            break;
        case TrsTag::SAMPLE_CODING:
            if (len >= 1) {
                // lower nibble = bytes per sample, bit 4 = float
                uint8_t coding       = v[0];
                int     sz           = coding & 0x0F;
                bool    is_float     = (coding & 0x10) != 0;
                header_.sample_size  = (sz > 0) ? sz : 1;
                if (is_float && sz == 4)
                    header_.sample_type = SampleType::FLOAT32;
                else if (sz == 2)
                    header_.sample_type = SampleType::INT16;
                else if (sz == 4)
                    header_.sample_type = SampleType::INT32;
                else
                    header_.sample_type = SampleType::INT8;
            }
            break;
        case TrsTag::DATA_LENGTH:
            if (len >= 2) header_.data_length = le16(v);
            break;
        case TrsTag::TITLE_SPACE:
            if (len >= 1) header_.title_space = v[0];
            break;
        case TrsTag::GLOBAL_TITLE:
            header_.global_title = std::string(reinterpret_cast<const char*>(v), len);
            break;
        case TrsTag::DESCRIPTION:
            header_.description = std::string(reinterpret_cast<const char*>(v), len);
            break;
        case TrsTag::LABEL_X:
            header_.label_x = std::string(reinterpret_cast<const char*>(v), len);
            break;
        case TrsTag::LABEL_Y:
            header_.label_y = std::string(reinterpret_cast<const char*>(v), len);
            break;
        case TrsTag::SCALE_X:
            if (len >= 4) header_.scale_x = lef32(v);
            break;
        case TrsTag::SCALE_Y:
            if (len >= 4) header_.scale_y = lef32(v);
            break;
        case TrsTag::TRS_VERSION:
            if (len >= 1) header_.trs_version = v[0];
            break;
        case TrsTag::TRACE_PARAMETER_MAP: {
            // Format: uint16 count, then entries:
            //   uint16 name_len, name bytes, uint8 type, uint16 count, uint16 offset
            // where count is the number of elements (a double is 1, not 8).
            if (len < 2) break;
            header_.raw_param_defs.assign(v, v + len);
            size_t j = 0;
            uint16_t count = static_cast<uint16_t>(v[j] | (v[j+1] << 8)); j += 2;
            for (uint16_t e = 0; e < count && j + 7 <= len; e++) {
                if (j + 2 > len) break;
                uint16_t nl = static_cast<uint16_t>(v[j] | (v[j+1] << 8)); j += 2;
                if (j + nl + 5 > len) break;
                std::string name(reinterpret_cast<const char*>(v + j), nl); j += nl;
                TrsTraceParam p;
                p.type   = v[j];                                              j += 1;
                p.count  = static_cast<uint16_t>(v[j] | (v[j+1] << 8));      j += 2;
                p.offset = static_cast<uint16_t>(v[j] | (v[j+1] << 8));      j += 2;
                p.length = static_cast<uint16_t>(std::min(0xFFFF, p.count * trsParamElemSize(p.type)));
                p.is_unsigned = p.type == TrsParamType::BYTE;   // key and data bytes
                header_.param_map[name] = p;
            }
            break;
        }
        case TrsTag::TRACE_SET_PARAMETERS: {
            // Format: uint16 count, then entries:
            //   uint16 name_len, name bytes, uint8 type, uint16 count, value
            // (count elements; a string's count is its length in bytes).
            if (len < 2) break;
            header_.raw_set_params.assign(v, v + len);
            size_t j = 0;
            const uint16_t count = static_cast<uint16_t>(v[j] | (v[j+1] << 8)); j += 2;
            for (uint16_t e = 0; e < count; e++) {
                if (j + 2 > len) break;
                const uint16_t nl = static_cast<uint16_t>(v[j] | (v[j+1] << 8)); j += 2;
                if (j + nl + 3 > len) break;
                TrsSetParam sp;
                sp.name.assign(reinterpret_cast<const char*>(v + j), nl); j += nl;
                sp.type  = v[j];                                              j += 1;
                sp.count = static_cast<uint16_t>(v[j] | (v[j+1] << 8));      j += 2;
                const size_t nb = static_cast<size_t>(sp.count) * static_cast<size_t>(trsParamElemSize(sp.type));
                if (j + nb > len) break;
                sp.value.assign(v + j, v + j + nb); j += nb;
                header_.set_params.push_back(std::move(sp));
            }
            break;
        }
        default:
            break; // unknown tag — skip
        }
        pos += len;
    }

    if (trace_block_offset_ == 0) {
        error = "TRACE_BLOCK tag (0x5F) not found — not a valid TRS file";
        return false;
    }
    if (header_.num_samples <= 0) {
        error = "NUMBER_SAMPLES not set or zero";
        return false;
    }

    bytes_per_trace_ = header_.title_space
                     + header_.data_length
                     + static_cast<int64_t>(header_.num_samples) * header_.sample_size;

    if (bytes_per_trace_ <= 0) {
        error = "Computed bytes-per-trace is zero — invalid header";
        return false;
    }
    return true;
}

int64_t TrsFile::traceByteOffset(int32_t trace_idx) const {
    return trace_block_offset_ + static_cast<int64_t>(trace_idx) * bytes_per_trace_;
}

int64_t TrsFile::readSamples(int32_t trace_idx, int64_t sample_offset,
                              int64_t count, float* buf) const {
    // In-memory mode (from openFromArray)
    if (!mem_samples_.empty()) {
        if (trace_idx < 0 || trace_idx >= header_.num_traces) return 0;
        int64_t avail = header_.num_samples - sample_offset;
        if (avail <= 0) return 0;
        count = std::min(count, avail);
        const float* src = mem_samples_.data()
                         + static_cast<size_t>(trace_idx) * static_cast<size_t>(header_.num_samples)
                         + static_cast<size_t>(sample_offset);
        std::memcpy(buf, src, static_cast<size_t>(count) * sizeof(float));
        return count;
    }
    if (!parts_.empty()) {
        int32_t local = 0;
        const TrsFile* part = locate(trace_idx, local);
        return part ? part->readSamples(local, sample_offset, count, buf) : 0;
    }

    if (!mmap_ptr_ || trace_idx < 0 || trace_idx >= header_.num_traces)
        return 0;

    int64_t avail = header_.num_samples - sample_offset;
    if (avail <= 0) return 0;
    count = std::min(count, avail);

    int64_t byte_off = traceByteOffset(trace_idx)
                     + header_.title_space
                     + dataBytesInFile()
                     + sample_offset * header_.sample_size;

    if (byte_off < 0 ||
        byte_off + count * header_.sample_size > static_cast<int64_t>(mmap_size_))
        return 0;

    const uint8_t* ptr = static_cast<const uint8_t*>(mmap_ptr_) + byte_off;

    switch (header_.sample_type) {
    case SampleType::INT8: {
        const auto* src = reinterpret_cast<const int8_t*>(ptr);
        for (int64_t i = 0; i < count; i++) buf[i] = static_cast<float>(src[i]);
        break;
    }
    // Samples sit wherever the header and data bytes leave them, so a 16- or
    // 32-bit one is often at an odd address: read through memcpy, which
    // compiles to the same unaligned load without the undefined behaviour
    // (a vectorised loop may assume alignment for a typed pointer).
    case SampleType::INT16:
        for (int64_t i = 0; i < count; i++) {
            int16_t v;
            std::memcpy(&v, ptr + i * 2, 2);
            buf[i] = static_cast<float>(v);
        }
        break;
    case SampleType::INT32:
        for (int64_t i = 0; i < count; i++) {
            int32_t v;
            std::memcpy(&v, ptr + i * 4, 4);
            buf[i] = static_cast<float>(v);
        }
        break;
    case SampleType::FLOAT32:
        std::memcpy(buf, ptr, static_cast<size_t>(count) * sizeof(float));
        break;
    }
    return count;
}

float TrsFile::readSample(int32_t trace_idx, int64_t sample_idx) const {
    float v = 0.0f;
    readSamples(trace_idx, sample_idx, 1, &v);
    return v;
}

std::vector<uint8_t> TrsFile::readData(int32_t trace_idx) const {
    // In-memory mode, or data attached to a mapped matrix
    if (!mem_samples_.empty() || !mem_data_.empty()) {
        if (trace_idx < 0 || trace_idx >= header_.num_traces
                || header_.data_length <= 0 || mem_data_.empty())
            return {};
        const uint8_t* src = mem_data_.data()
                           + static_cast<size_t>(trace_idx) * static_cast<size_t>(header_.data_length);
        return {src, src + header_.data_length};
    }
    if (!parts_.empty()) {
        int32_t local = 0;
        const TrsFile* part = locate(trace_idx, local);
        return part ? part->readData(local) : std::vector<uint8_t>{};
    }

    if (!mmap_ptr_ || trace_idx < 0 || trace_idx >= header_.num_traces
        || header_.data_length <= 0)
        return {};

    int64_t byte_off = traceByteOffset(trace_idx) + header_.title_space;
    if (byte_off + header_.data_length > static_cast<int64_t>(mmap_size_))
        return {};

    const uint8_t* ptr = static_cast<const uint8_t*>(mmap_ptr_) + byte_off;
    return {ptr, ptr + header_.data_length};
}

void TrsFile::prefetch(const std::function<bool(int64_t, int64_t)>& progress) const {
    if (!parts_.empty()) {   // each file in turn, progress over all of them
        int64_t total = 0, base = 0;
        for (const auto& p : parts_) total += static_cast<int64_t>(p->mmap_size_);
        bool go_on = true;
        for (const auto& p : parts_) {
            p->prefetch([&](int64_t done, int64_t) {
                go_on = !progress || progress(base + done, total);
                return go_on;
            });
            if (!go_on) return;
            base += static_cast<int64_t>(p->mmap_size_);
        }
        return;
    }
    if (!mmap_ptr_ || mmap_size_ == 0) return;   // nothing mapped, or in-memory mode

    constexpr size_t kChunkBytes = 64ULL << 20;  // 64 MB per step between progress callbacks
    constexpr size_t kPageStride = 4096;         // touch one byte per page — enough to fault it in

    const auto* base = static_cast<const volatile uint8_t*>(mmap_ptr_);
    size_t done = 0;
    while (done < mmap_size_) {
        size_t end = std::min(mmap_size_, done + kChunkBytes);
        volatile uint8_t sink = 0;
        for (size_t p = done; p < end; p += kPageStride) sink += base[p];
        (void)sink;
        done = end;
        if (progress && !progress(static_cast<int64_t>(done), static_cast<int64_t>(mmap_size_)))
            return;   // caller skipped/cancelled — remaining pages fault in lazily on first use
    }
}

void TrsFile::willNeed(int32_t trace_idx, int64_t sample_offset, int64_t count) const {
    if (!parts_.empty()) {
        int32_t local = 0;
        if (const TrsFile* part = locate(trace_idx, local)) part->willNeed(local, sample_offset, count);
        return;
    }
    if (!mmap_ptr_ || trace_idx < 0 || trace_idx >= header_.num_traces || count <= 0) return;
    sample_offset = std::max<int64_t>(0, sample_offset);
    count = std::min<int64_t>(count, header_.num_samples - sample_offset);
    if (count <= 0) return;
    const int64_t data_off = traceByteOffset(trace_idx) + header_.title_space;
    const int64_t win_off  = data_off + dataBytesInFile() + sample_offset * header_.sample_size;
    const int64_t win_end  = std::min<int64_t>(win_off + count * header_.sample_size,
                                               static_cast<int64_t>(mmap_size_));
    const int64_t page = sysconf(_SC_PAGESIZE);
    auto advise = [&](int64_t lo, int64_t hi) {
        lo = lo / page * page;
        if (hi > lo)
            madvise(static_cast<uint8_t*>(mmap_ptr_) + lo, static_cast<size_t>(hi - lo),
                    MADV_WILLNEED);
    };
    // The data bytes (read first, for the group) and the window: one range
    // when they are close, two when the window starts far into the trace.
    if (win_off - data_off <= 64 * 1024) {
        advise(data_off, win_end);
    } else {
        advise(data_off, data_off + std::max<int64_t>(1, dataBytesInFile()));
        advise(win_off, win_end);
    }
}
