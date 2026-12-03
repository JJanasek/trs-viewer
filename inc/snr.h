#pragma once
#include "trace_window.h"
#include "processing.h"
#include "trs_file.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

// Online SNR accumulator: SNR[s] = Var(E[T[s]|class]) / E[Var(T[s]|class)]
//
// Supports up to num_classes distinct integer class labels [0, num_classes).
// Memory: 2 * num_classes * num_samples * sizeof(double).
class SNRAccumulator {
public:
    SNRAccumulator(int32_t num_samples, int32_t num_classes);

    // class_label must be in [0, num_classes). Silently ignored otherwise.
    void addTrace(int32_t class_label, const float* samples, int32_t count);

    // Compute per-sample SNR into out (resized to num_samples).
    // Returns false if fewer than 2 classes have >= 2 traces each.
    bool compute(std::vector<float>& out, std::string& error) const;

    int32_t numClasses()  const { return num_classes_; }
    int32_t numSamples()  const { return num_samples_; }
    int64_t countClass(int32_t k) const;
    int64_t totalTraces() const;

private:
    int32_t num_samples_;
    int32_t num_classes_;
    std::vector<std::vector<double>> sum_;   // [class][sample]
    std::vector<std::vector<double>> sum2_;  // [class][sample]
    std::vector<int64_t>             N_;     // [class]
};

// ---------------------------------------------------------------------------
// Whole runs over a trace file, as Analyze › SNR and Static SNR do them.
//
// Traces [first, first+count) are read from raw sample eff_first_sample for
// raw_ns samples and put through `pipeline`; effective_samples is the length
// that leaves the pipeline (processedCountForRaw). progress(done, total)
// returns false to cancel. False with err set on failure ("Cancelled." when
// cancelled).
// ---------------------------------------------------------------------------

// SNR over classes taken from data byte byte_idx: its value, or (use_sbox) the
// AES S-box of it xor key_byte, and (use_hw) the Hamming weight of that.
// n_classes is 9 with use_hw, else 256. skipped_out counts traces without
// that byte or whose samples can't be read. With an alignment (reads), every
// trace is read moved by its shift, and traces it leaves out are not used.
bool computeSNR(TrsFile* file,
                const std::vector<std::shared_ptr<ITransform>>& pipeline,
                int32_t first, int32_t count,
                int64_t eff_first_sample, int64_t raw_ns,
                int64_t effective_samples,
                int32_t byte_idx, bool use_hw, bool use_sbox,
                uint8_t key_byte, int32_t n_classes,
                const std::function<bool(int64_t, int64_t)>& progress,
                std::vector<float>& snr_out, int64_t& total_out,
                int32_t& skipped_out, std::string& err,
                const ShiftedReads& reads = {});

// |mean / standard deviation| per sample over the traces: the same operation
// repeated, so the deviation is noise alone.
bool computeStaticSNR(TrsFile* file,
                      const std::vector<std::shared_ptr<ITransform>>& pipeline,
                      int32_t first, int32_t count,
                      int64_t eff_first_sample, int64_t raw_ns,
                      int64_t effective_samples,
                      const std::function<bool(int64_t, int64_t)>& progress,
                      std::vector<float>& snr_out, int64_t& total_out,
                      std::string& err, const ShiftedReads& reads = {});
