#pragma once
// trs-cli ta files: statistics, POI scores (and later models, posteriors),
// all .npz with a "meta" entry holding JSON (json.loads(z["meta"].tobytes())).

#include "ta/class_stats.h"
#include "ta/model.h"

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
// The same from an archive already read (`path` only names it in messages),
// so a caller that has to look at the meta first reads the file once.
bool loadStats(const NpzFile& f, const std::string& path, ClassStats& st, std::string& err);

// A trained model: templates for each variable (unfitted ones have no POIs)
// and meta describing how to read traces for it.
struct ModelFile {
    std::vector<Variable> vars;
    std::vector<Template> templates;
    std::vector<uint8_t> fitted;
    std::vector<int32_t> profile_traces;   // the traces it was fitted on (attack refuses them)
    QJsonObject meta;
};
bool saveModel(const std::string& path, const ModelFile& m, std::string& err);
bool loadModel(const std::string& path, ModelFile& m, std::string& err);

// Posteriors of a set of traces: what attack and crossfit write and evaluate
// and calibrate read. Dense kinds hold every class; topk the K most likely.
struct Posteriors {
    std::string kind = "logpmf";        // logpmf, prob, llr, topk
    int64_t n = 0, V = 0, C = 0;        // traces, variables, classes (the most of any variable)
    std::vector<int32_t> n_classes;     // per variable
    std::vector<float> logp;            // dense: n × V × C, natural log, normalised (−inf: impossible)
    int K = 0;                          // topk
    std::vector<int32_t> idx;           // topk: n × V × K, most likely first
    std::vector<float> top_logp;        // topk: their log-probabilities
    std::vector<float> log_rest;        // topk: n × V, log of the remaining probability
    std::vector<int32_t> truth;         // n × V; −1 = unknown
    std::vector<int32_t> truth_rank;    // n × V: rank of the truth (0 = most likely, ties half down), −1 unknown
    std::vector<float> truth_logp;      // n × V
    std::vector<uint8_t> valid;         // n: 0 = the trace couldn't be read; its rows are the prior
    std::vector<int32_t> traces;        // n: trace numbers
    std::vector<int32_t> fold;          // n: crossfit fold (empty otherwise)
    std::vector<double> log_prior;      // V × C
    std::vector<int32_t> fitted;        // V
    QJsonObject meta;
};
bool writePosteriors(const std::string& path, const Posteriors& p, std::string& err);
// Dense kinds come back as logp whatever they were stored as (prob, llr).
bool readPosteriors(const std::string& path, Posteriors& p, std::string& err);

// The pipeline of a Chain file as stored in meta (its steps as JSON); [] for none.
QJsonArray pipelineJson(const std::string& chain_path);

}  // namespace ta
