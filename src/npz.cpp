#include "npz.h"

#include "file_format.h"

#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QSaveFile>

#include <zlib.h>

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>

// ---------------------------------------------------------------------------
// Minimal uncompressed NPZ writer (ZIP STORE method, no compression).
// ---------------------------------------------------------------------------

static void zip_write_u16(std::vector<uint8_t>& v, uint16_t x) {
    v.push_back(uint8_t(x));      v.push_back(uint8_t(x >> 8));
}
static void zip_write_u32(std::vector<uint8_t>& v, uint32_t x) {
    v.push_back(uint8_t(x));      v.push_back(uint8_t(x >> 8));
    v.push_back(uint8_t(x >> 16)); v.push_back(uint8_t(x >> 24));
}

uint64_t NpzStream::archiveBytes(const std::vector<std::pair<std::string, uint64_t>>& entries) {
    uint64_t total = 22;   // end of central directory
    for (const auto& [name, size] : entries) total += 30 + 46 + 2 * name.size() + size;
    return total;
}

bool NpzStream::fits(const std::vector<std::pair<std::string, uint64_t>>& entries, QString& err) {
    const uint64_t total = archiveBytes(entries);
    if (total < 0xFFFFFFFFull && entries.size() <= 0xFFFF) return true;
    err = QString("The archive would be %1 GB; .npz files written here hold at most 4 GB. "
                  "Export as .npy instead, or fewer traces or samples.")
              .arg(static_cast<double>(total) / (1024.0 * 1024 * 1024), 0, 'f', 1);
    return false;
}

NpzStream::NpzStream(const QString& path) : file_(path), path_(path) {}

bool NpzStream::open(QString& err) {
    if (file_.open(QIODevice::WriteOnly)) return true;
    err = "Cannot create: " + path_;
    return false;
}

bool NpzStream::put(const void* p, size_t n) {
    ok_ = ok_ && file_.write(static_cast<const char*>(p), static_cast<qint64>(n)) == static_cast<qint64>(n);
    return ok_;
}

bool NpzStream::failed(QString& err) {
    err = "Writing " + path_ + " failed (disk full?).";
    return false;
}

bool NpzStream::beginEntry(const std::string& name, uint64_t size, QString& err) {
    if (in_entry_ || offset_ + 30 + name.size() + size >= 0xFFFFFFFFull || entries_.size() >= 0xFFFF) {
        err = in_entry_ ? QString("An archive entry is still open.")
                        : QString("The archive would pass 4 GB; .npz files written here hold at most 4 GB.");
        return false;
    }
    entries_.push_back({name, 0, static_cast<uint32_t>(size), static_cast<uint32_t>(offset_)});
    std::vector<uint8_t> buf;
    zip_write_u32(buf, 0x04034b50u); // local file header
    zip_write_u16(buf, 20);          // version needed: 2.0
    zip_write_u16(buf, 0);           // flags
    zip_write_u16(buf, 0);           // compression: store
    zip_write_u16(buf, 0);           // mod time
    zip_write_u16(buf, 0);           // mod date
    zip_write_u32(buf, 0);           // CRC-32: patched by endEntry()
    zip_write_u32(buf, static_cast<uint32_t>(size));   // compressed size
    zip_write_u32(buf, static_cast<uint32_t>(size));   // uncompressed size
    zip_write_u16(buf, static_cast<uint16_t>(name.size()));
    zip_write_u16(buf, 0);           // extra field length
    buf.insert(buf.end(), name.begin(), name.end());
    if (!put(buf.data(), buf.size())) return failed(err);
    offset_ += buf.size();
    crc_ = ::crc32(0L, Z_NULL, 0);
    written_ = 0;
    in_entry_ = true;
    return true;
}

bool NpzStream::append(const void* p, size_t n, QString& err) {
    const Entry& e = entries_.back();
    if (!in_entry_ || written_ + n > e.size) {
        err = "More bytes than the archive entry was declared with.";
        return false;
    }
    const auto* b = static_cast<const uint8_t*>(p);
    for (size_t left = n; left > 0;) {   // zlib's crc32 takes uInt lengths
        const uInt k = static_cast<uInt>(std::min<size_t>(left, 1u << 30));
        crc_ = ::crc32(crc_, b, k);
        b += k;
        left -= k;
    }
    if (!put(p, n)) return failed(err);
    written_ += n;
    offset_ += n;
    return true;
}

bool NpzStream::endEntry(QString& err) {
    Entry& e = entries_.back();
    if (!in_entry_ || written_ != e.size) {
        err = "The archive entry got fewer bytes than declared.";
        return false;
    }
    e.crc = static_cast<uint32_t>(crc_);
    std::vector<uint8_t> buf;
    zip_write_u32(buf, e.crc);
    // The CRC sits 14 bytes into the local header.
    ok_ = ok_ && file_.seek(static_cast<qint64>(e.offset) + 14);
    if (!put(buf.data(), buf.size())) return failed(err);
    ok_ = ok_ && file_.seek(static_cast<qint64>(offset_));
    if (!ok_) return failed(err);
    in_entry_ = false;
    return true;
}

bool NpzStream::commit(QString& err) {
    if (in_entry_) { err = "An archive entry is still open."; return false; }
    std::vector<uint8_t> buf;
    for (const Entry& e : entries_) {
        zip_write_u32(buf, 0x02014b50u); // central dir signature
        zip_write_u16(buf, 20);          // version made by
        zip_write_u16(buf, 20);          // version needed
        zip_write_u16(buf, 0);           // flags
        zip_write_u16(buf, 0);           // compression: store
        zip_write_u16(buf, 0);           // mod time
        zip_write_u16(buf, 0);           // mod date
        zip_write_u32(buf, e.crc);
        zip_write_u32(buf, e.size);
        zip_write_u32(buf, e.size);
        zip_write_u16(buf, static_cast<uint16_t>(e.name.size()));
        zip_write_u16(buf, 0);  zip_write_u16(buf, 0);
        zip_write_u16(buf, 0);  zip_write_u16(buf, 0);
        zip_write_u32(buf, 0);  zip_write_u32(buf, e.offset);
        buf.insert(buf.end(), e.name.begin(), e.name.end());
    }
    const uint32_t cd_size = static_cast<uint32_t>(buf.size());
    const uint16_t n = static_cast<uint16_t>(entries_.size());
    zip_write_u32(buf, 0x06054b50u);     // end of central directory
    zip_write_u16(buf, 0);  zip_write_u16(buf, 0);
    zip_write_u16(buf, n);  zip_write_u16(buf, n);
    zip_write_u32(buf, cd_size);
    zip_write_u32(buf, static_cast<uint32_t>(offset_));
    zip_write_u16(buf, 0);  // comment length
    if (!put(buf.data(), buf.size()) || !file_.commit()) return failed(err);
    return true;
}

bool saveNpz(const QString& path,
             const std::vector<std::pair<std::string, std::vector<uint8_t>>>& entries,
             QString& err)
{
    std::vector<std::pair<std::string, uint64_t>> sizes;
    for (const auto& [name, data] : entries) sizes.push_back({name, data.size()});
    if (!NpzStream::fits(sizes, err)) return false;
    NpzStream z(path);
    if (!z.open(err)) return false;
    for (const auto& [name, data] : entries)
        if (!z.beginEntry(name, data.size(), err) || !z.append(data.data(), data.size(), err)
            || !z.endEntry(err))
            return false;
    return z.commit(err);
}

// ---------------------------------------------------------------------------
// Minimal NPZ reader: returns named entries as raw byte vectors.
// Supports STORE (method 0) and DEFLATE (method 8) compression.
// ---------------------------------------------------------------------------

bool loadNpz(const QString& path,
             std::map<std::string, std::vector<uint8_t>>& entries,
             QString& err)
{
    FILE* fp = std::fopen(path.toLocal8Bit().constData(), "rb");
    if (!fp) { err = "Cannot open: " + path; return false; }

    // Find end-of-central-directory by scanning backwards
    std::fseek(fp, 0, SEEK_END);
    long file_size = std::ftell(fp);
    if (file_size < 22) { std::fclose(fp); err = "File too small to be NPZ."; return false; }

    const int max_search = std::min((long)65558, file_size);
    std::vector<uint8_t> tail(static_cast<size_t>(max_search));
    std::fseek(fp, file_size - max_search, SEEK_SET);
    std::fread(tail.data(), 1, tail.size(), fp);

    int eocd_off = -1;
    for (int i = static_cast<int>(tail.size()) - 22; i >= 0; i--) {
        if (tail[i] == 0x50 && tail[i+1] == 0x4B && tail[i+2] == 0x05 && tail[i+3] == 0x06) {
            eocd_off = i;
            break;
        }
    }
    if (eocd_off < 0) { std::fclose(fp); err = "No EOCD found; not a valid ZIP/NPZ."; return false; }

    const uint8_t* eocd = tail.data() + eocd_off;
    uint16_t n_entries  = static_cast<uint16_t>(eocd[8])  | (static_cast<uint16_t>(eocd[9])  << 8);
    uint32_t cd_size    = static_cast<uint32_t>(eocd[12]) | (static_cast<uint32_t>(eocd[13]) << 8)
                        | (static_cast<uint32_t>(eocd[14]) << 16) | (static_cast<uint32_t>(eocd[15]) << 24);
    uint32_t cd_offset  = static_cast<uint32_t>(eocd[16]) | (static_cast<uint32_t>(eocd[17]) << 8)
                        | (static_cast<uint32_t>(eocd[18]) << 16) | (static_cast<uint32_t>(eocd[19]) << 24);

    std::vector<uint8_t> cd(cd_size);
    std::fseek(fp, static_cast<long>(cd_offset), SEEK_SET);
    if (std::fread(cd.data(), 1, cd_size, fp) != cd_size) {
        std::fclose(fp); err = "Cannot read central directory."; return false;
    }

    size_t pos = 0;
    for (uint16_t ei = 0; ei < n_entries; ei++) {
        if (pos + 46 > cd.size()) break;
        if (cd[pos] != 0x50 || cd[pos+1] != 0x4B || cd[pos+2] != 0x01 || cd[pos+3] != 0x02) break;
        uint16_t method   = static_cast<uint16_t>(cd[pos+10]) | (static_cast<uint16_t>(cd[pos+11]) << 8);
        uint32_t comp_sz  = static_cast<uint32_t>(cd[pos+20]) | (static_cast<uint32_t>(cd[pos+21]) << 8)
                          | (static_cast<uint32_t>(cd[pos+22]) << 16) | (static_cast<uint32_t>(cd[pos+23]) << 24);
        uint32_t uncomp_sz= static_cast<uint32_t>(cd[pos+24]) | (static_cast<uint32_t>(cd[pos+25]) << 8)
                          | (static_cast<uint32_t>(cd[pos+26]) << 16) | (static_cast<uint32_t>(cd[pos+27]) << 24);
        uint16_t fname_len= static_cast<uint16_t>(cd[pos+28]) | (static_cast<uint16_t>(cd[pos+29]) << 8);
        uint16_t extra_len= static_cast<uint16_t>(cd[pos+30]) | (static_cast<uint16_t>(cd[pos+31]) << 8);
        uint16_t comm_len = static_cast<uint16_t>(cd[pos+32]) | (static_cast<uint16_t>(cd[pos+33]) << 8);
        uint32_t lh_offset= static_cast<uint32_t>(cd[pos+42]) | (static_cast<uint32_t>(cd[pos+43]) << 8)
                          | (static_cast<uint32_t>(cd[pos+44]) << 16) | (static_cast<uint32_t>(cd[pos+45]) << 24);
        std::string fname(reinterpret_cast<const char*>(cd.data() + pos + 46), fname_len);
        pos += 46 + fname_len + extra_len + comm_len;

        if (method != 0 && method != 8) {
            err = QString("Entry '%1' uses compression method %2; only STORE (0) and DEFLATE (8) are supported.")
                      .arg(QString::fromStdString(fname)).arg(method);
            std::fclose(fp); return false;
        }

        // Read local file header to find data offset
        std::fseek(fp, static_cast<long>(lh_offset) + 26, SEEK_SET);
        uint8_t lh_extra[4] = {};
        std::fread(lh_extra, 1, 4, fp);
        uint16_t lh_fname_len = static_cast<uint16_t>(lh_extra[0]) | (static_cast<uint16_t>(lh_extra[1]) << 8);
        uint16_t lh_extra_len = static_cast<uint16_t>(lh_extra[2]) | (static_cast<uint16_t>(lh_extra[3]) << 8);
        long data_off = static_cast<long>(lh_offset) + 30 + lh_fname_len + lh_extra_len;
        std::fseek(fp, data_off, SEEK_SET);

        std::vector<uint8_t> data(uncomp_sz);
        if (method == 0) {
            // STORE — raw bytes
            if (std::fread(data.data(), 1, uncomp_sz, fp) != uncomp_sz) {
                err = QString("Truncated data for entry '%1'.").arg(QString::fromStdString(fname));
                std::fclose(fp); return false;
            }
        } else {
            // DEFLATE (raw, no zlib wrapper) — inflate with -MAX_WBITS
            std::vector<uint8_t> comp(comp_sz);
            if (std::fread(comp.data(), 1, comp_sz, fp) != comp_sz) {
                err = QString("Truncated compressed data for entry '%1'.").arg(QString::fromStdString(fname));
                std::fclose(fp); return false;
            }
            z_stream zs{};
            if (inflateInit2(&zs, -MAX_WBITS) != Z_OK) {
                err = "zlib inflateInit2 failed."; std::fclose(fp); return false;
            }
            zs.next_in  = comp.data();
            zs.avail_in = static_cast<uInt>(comp_sz);
            zs.next_out = data.data();
            zs.avail_out= static_cast<uInt>(uncomp_sz);
            int zret = inflate(&zs, Z_FINISH);
            inflateEnd(&zs);
            if (zret != Z_STREAM_END) {
                err = QString("DEFLATE decompression failed for entry '%1' (zlib code %2).")
                          .arg(QString::fromStdString(fname)).arg(zret);
                std::fclose(fp); return false;
            }
        }
        entries[fname] = std::move(data);
    }

    std::fclose(fp);
    return true;
}
bool parseNpyBytes(const std::vector<uint8_t>& buf, std::vector<float>& data,
                   std::vector<int64_t>& shape, QString& err)
{
    NpyHeader h;
    std::string e;
    if (!parseNpyHeader(buf.data(), buf.size(), h, e)) { err = QString::fromStdString(e); return false; }
    if (!npySupported(h)) {
        err = QString("Unsupported NPY dtype '%1'.").arg(QString::fromStdString(h.descr)); return false;
    }
    if (h.shape.empty()) { err = "The NPY array is a scalar."; return false; }
    if (h.fortran_order && h.shape.size() > 1) {
        err = "Fortran-ordered (column-major) NPY arrays are not supported."; return false;
    }
    const int64_t n = npyElementCount(h);
    if (n > static_cast<int64_t>((buf.size() - h.data_offset) / static_cast<size_t>(h.elem_size))) {
        err = "NPY data truncated."; return false;
    }
    shape = h.shape;
    data.resize(static_cast<size_t>(n));
    const uint8_t* src = buf.data() + h.data_offset;
    if (h.descr == "<f4") {
        std::memcpy(data.data(), src, static_cast<size_t>(n) * sizeof(float));
    } else {
        for (int64_t i = 0; i < n; i++)
            data[static_cast<size_t>(i)] = static_cast<float>(npyValueAsDouble(h, src + i * h.elem_size));
    }
    return true;
}

bool loadNpyFile(const QString& path, std::vector<float>& data, std::vector<int64_t>& shape,
                 QString& err)
{
    QFile f(path);
    if (!f.open(QIODevice::ReadOnly)) { err = "Cannot open " + path; return false; }
    const qint64 size = f.size();
    std::vector<uint8_t> buf(static_cast<size_t>(size));
    if (f.read(reinterpret_cast<char*>(buf.data()), size) != size) {
        err = "Reading " + path + " failed: " + f.errorString(); return false;
    }
    return parseNpyBytes(buf, data, shape, err);
}

bool saveNpy(const QString& path, const std::string& dtype, const std::vector<int64_t>& shape,
             const void* data, size_t data_bytes, QString& err)
{
    const std::vector<uint8_t> hdr = buildNpyHeader(dtype, shape);
    QSaveFile f(path);
    const auto put = [&](const void* p, size_t n) {
        return f.write(static_cast<const char*>(p), static_cast<qint64>(n)) == static_cast<qint64>(n);
    };
    if (!f.open(QIODevice::WriteOnly) || !put(hdr.data(), hdr.size()) || !put(data, data_bytes)
        || !f.commit()) {
        err = "Writing " + path + " failed: " + f.errorString();
        return false;
    }
    return true;
}

bool parseNpyArray(const std::vector<uint8_t>& buf, NpyArray& out, QString& err)
{
    out = NpyArray{};
    std::string e;
    if (!parseNpyHeader(buf.data(), buf.size(), out, e)) { err = QString::fromStdString(e); return false; }
    if (!npySupported(out)) {
        err = QString("Unsupported dtype '%1' in NPY entry.").arg(QString::fromStdString(out.descr));
        return false;
    }
    out.payload.assign(buf.begin() + static_cast<std::ptrdiff_t>(out.data_offset), buf.end());
    if (npyElementCount(out) > static_cast<int64_t>(out.payload.size()) / out.elem_size) {
        err = "NPY entry is truncated: its data is shorter than its shape."; return false;
    }
    return true;
}

namespace {

std::string withoutNpySuffix(const std::string& entry) {
    if (entry.size() > 4 && entry.compare(entry.size() - 4, 4, ".npy") == 0)
        return entry.substr(0, entry.size() - 4);
    return entry;
}

// One element of a byte matrix as a byte. Little-endian, so for an integer
// that is its low byte.
uint8_t elementAsByte(const uint8_t* p, uint8_t param_type) {
    if (param_type == TrsParamType::FLOAT) {
        float v;
        std::memcpy(&v, p, sizeof v);
        return static_cast<uint8_t>(static_cast<int64_t>(v) & 0xFF);
    }
    if (param_type == TrsParamType::DOUBLE) {
        double v;
        std::memcpy(&v, p, sizeof v);
        return static_cast<uint8_t>(static_cast<int64_t>(v) & 0xFF);
    }
    return p[0];
}

}  // namespace

void packTraceLabels(const std::map<std::string, std::vector<uint8_t>>& entries,
                     int64_t n_traces, const std::string& skip_entry, TraceLabels& out)
{
    out = TraceLabels{};
    struct Column {
        std::string name;
        NpyArray    array;
        int64_t     elements = 1;      // per trace
        bool        as_bytes = false;  // one byte per element, see the header
    };
    std::vector<Column> columns;
    for (const auto& [entry, bytes] : entries) {
        if (entry == skip_entry) continue;
        Column c;
        c.name = withoutNpySuffix(entry);
        QString perr;
        const bool parsed = parseNpyArray(bytes, c.array, perr);
        if (c.array.shape.empty() || c.array.shape[0] != n_traces) continue;
        if (!parsed || (c.array.fortran_order && c.array.shape.size() > 1)) {
            out.unusable.push_back(c.name);
            continue;
        }
        for (size_t d = 1; d < c.array.shape.size(); d++) c.elements *= c.array.shape[d];
        const int64_t row_bytes = c.elements * c.array.elem_size;
        if (row_bytes <= 0 || static_cast<int64_t>(c.array.payload.size()) < n_traces * row_bytes) {
            out.unusable.push_back(c.name);
            continue;
        }
        columns.push_back(std::move(c));
    }

    // The byte matrix, if there is one, goes first.
    for (const char* name : {"data", "labels", "textin", "plaintext"}) {
        auto it = std::find_if(columns.begin(), columns.end(), [&](const Column& c) {
            return c.name == name && c.array.shape.size() == 2;
        });
        if (it == columns.end()) continue;
        it->as_bytes = true;
        std::rotate(columns.begin(), it, it + 1);
        break;
    }

    int64_t offset = 0;
    std::vector<Column> kept;
    for (Column& c : columns) {
        const int64_t row_bytes = c.as_bytes ? c.elements : c.elements * c.array.elem_size;
        if (offset + row_bytes > 32767 || c.elements > 0xFFFF) {   // data_length is an int16
            out.unusable.push_back(c.name);
            continue;
        }
        TrsTraceParam p;
        p.offset = static_cast<uint16_t>(offset);
        p.length = static_cast<uint16_t>(row_bytes);
        p.type   = c.as_bytes ? TrsParamType::BYTE : c.array.param_type;
        p.count  = static_cast<uint16_t>(c.elements);
        p.is_unsigned = c.as_bytes || c.array.is_unsigned;
        out.params[c.name] = p;
        offset += row_bytes;
        kept.push_back(std::move(c));
    }
    if (offset == 0) return;

    out.data_length = static_cast<int16_t>(offset);
    out.data.resize(static_cast<size_t>(n_traces) * static_cast<size_t>(offset));
    for (const Column& c : kept) {
        const TrsTraceParam& p = out.params.at(c.name);
        const size_t src_row = static_cast<size_t>(c.elements) * static_cast<size_t>(c.array.elem_size);
        for (int64_t t = 0; t < n_traces; t++) {
            const uint8_t* src = c.array.payload.data() + static_cast<size_t>(t) * src_row;
            uint8_t* dst = out.data.data() + static_cast<size_t>(t) * static_cast<size_t>(offset) + p.offset;
            if (!c.as_bytes) {
                std::memcpy(dst, src, src_row);
            } else {
                for (int64_t e = 0; e < c.elements; e++)
                    dst[e] = elementAsByte(src + e * c.array.elem_size, c.array.param_type);
            }
        }
    }
}

QString findLabelsNextTo(const QString& npy_path) {
    const QFileInfo fi(npy_path);
    const QString stem = fi.completeBaseName();
    for (const QString& name : {stem + "_labels.npz", stem + "-labels.npz", stem + ".labels.npz",
                                stem + ".npz", QString("labels.npz")}) {
        const QString candidate = fi.dir().filePath(name);
        if (QFileInfo::exists(candidate)) return candidate;
    }
    return {};
}

bool openNpzTraces(TrsFile& f, const std::string& path, std::string& error) {
    std::map<std::string, std::vector<uint8_t>> entries;
    QString err;
    if (!loadNpz(QString::fromStdString(path), entries, err)) { error = err.toStdString(); return false; }

    auto it = entries.find("traces.npy");
    if (it == entries.end()) it = entries.find("traces");
    if (it == entries.end()) {
        for (auto kv = entries.begin(); kv != entries.end(); ++kv) {
            NpyHeader h;
            std::string e;
            if (parseNpyHeader(kv->second.data(), kv->second.size(), h, e) && npySupported(h)
                && h.shape.size() == 2) { it = kv; break; }
        }
    }
    if (it == entries.end()) {
        error = "No 2-D traces array found. Expected an entry named 'traces' or 'traces.npy'.";
        return false;
    }
    std::vector<float> traces;
    std::vector<int64_t> sh;
    if (!parseNpyBytes(it->second, traces, sh, err)) { error = err.toStdString(); return false; }
    if (sh.size() != 2) {
        error = "Traces entry is " + std::to_string(sh.size()) + "-D; expected 2-D.";
        return false;
    }
    if (sh[0] < 1 || sh[1] < 1) { error = "Empty array."; return false; }

    TraceLabels labels;
    packTraceLabels(entries, sh[0], it->first, labels);
    f.openFromArray(traces.data(), static_cast<int32_t>(sh[0]), static_cast<int32_t>(sh[1]), path,
                    labels.data.empty() ? nullptr : labels.data.data(), labels.data_length);
    if (!labels.params.empty()) f.setParamMap(labels.params);
    return true;
}

void attachLabelsNextTo(TrsFile& f, const QString& npy_path, QString& note, QString& problem) {
    note.clear();
    problem.clear();
    const QString labels_path = findLabelsNextTo(npy_path);
    if (labels_path.isEmpty()) return;
    const QString name = QFileInfo(labels_path).fileName();
    std::map<std::string, std::vector<uint8_t>> entries;
    QString err;
    if (!loadNpz(labels_path, entries, err)) {
        problem = QString("%1 could not be read: %2").arg(name, err);
        return;
    }
    TraceLabels labels;
    packTraceLabels(entries, f.header().num_traces, {}, labels);
    if (labels.params.empty()) {
        problem = QString("%1 has no array with %2 rows (one per trace).").arg(name).arg(f.header().num_traces);
        return;
    }
    QStringList names;
    for (const auto& kv : labels.params) names << QString::fromStdString(kv.first);
    note = QString("Labels from %1: %2").arg(name, names.join(", "));
    if (!labels.unusable.empty()) {
        QStringList left_out;
        for (const auto& u : labels.unusable) left_out << QString::fromStdString(u);
        note += QString(" (left out: %1)").arg(left_out.join(", "));
    }
    f.attachData(labels.data.data(), labels.data_length, labels.params);
}

bool openTraceFile(TrsFile& f, const std::string& path, std::string& error) {
    // By the file's extension (file_format.h); anything else is tried as TRS.
    if (const FileFormatInfo* fmt = FileFormatRegistry::instance().forPath(QString::fromStdString(path));
        fmt && fmt->open)
        return fmt->open(f, path, error);
    return f.open(path, error);
}

QStringList traceFilesInFolder(const QString& folder) {
    const QDir dir(folder);
    for (const char* name : {"traces.npy", "traces.npz"})
        if (dir.exists(name)) return {dir.filePath(name)};
    QStringList found;
    const QStringList files = dir.entryList({"*.trs", "*.npy", "*.npz"}, QDir::Files, QDir::Name);
    for (const QString& f : files) {
        if (f.endsWith(".npz", Qt::CaseInsensitive)
            && (f.contains("label", Qt::CaseInsensitive)
                || dir.exists(QFileInfo(f).completeBaseName() + ".npy")))
            continue;
        found << dir.filePath(f);
    }
    if (!found.isEmpty()) return found;
    for (const QString& sub : dir.entryList(QDir::Dirs | QDir::NoDotAndDotDot, QDir::Name)) {
        const QDir subdir(dir.filePath(sub));
        for (const char* name : {"traces.npy", "traces.npz"})
            if (subdir.exists(name)) { found << subdir.filePath(name); break; }
    }
    return found;
}
