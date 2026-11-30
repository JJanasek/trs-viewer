#pragma once
// trs-cli ta files: statistics, POI scores (and later models, posteriors),
// all .npz with a "meta" entry holding JSON (json.loads(z["meta"].tobytes())).

#include "ta/class_stats.h"

#include <QJsonArray>
#include <QJsonObject>

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace ta {

using NpzEntries = std::vector<std::pair<std::string, std::vector<uint8_t>>>;

void addMeta(NpzEntries& e, const QJsonObject& meta);
bool writeNpz(const std::string& path, const NpzEntries& e, std::string& err);

// The npz read back: entries by name (without ".npy") and its meta.
struct NpzFile {
    std::map<std::string, std::vector<uint8_t>> entries;
    QJsonObject meta;
};
bool readNpz(const std::string& path, NpzFile& out, std::string& err);
// An entry as doubles / int64 with its shape; false if missing or not numeric.
bool getArray(const NpzFile& f, const std::string& name, std::vector<double>& out,
              std::vector<int64_t>& shape, std::string& err);
bool getArray(const NpzFile& f, const std::string& name, std::vector<int64_t>& out,
              std::vector<int64_t>& shape, std::string& err);

bool saveStats(const std::string& path, const ClassStats& st, const QJsonObject& meta, std::string& err);
bool loadStats(const std::string& path, ClassStats& st, QJsonObject& meta, std::string& err);

// The pipeline of a Chain file as stored in meta (its steps as JSON); [] for none.
QJsonArray pipelineJson(const std::string& chain_path);

}  // namespace ta
