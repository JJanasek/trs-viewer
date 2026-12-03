#include "snr.h"
#include <functional>
#include <algorithm>
#include <cmath>
#include <numeric>

SNRAccumulator::SNRAccumulator(int32_t num_samples, int32_t num_classes)
    : num_samples_(num_samples), num_classes_(num_classes)
{
    sum_ .assign(num_classes, std::vector<double>(num_samples, 0.0));
    sum2_.assign(num_classes, std::vector<double>(num_samples, 0.0));
    N_   .assign(num_classes, 0);
}

void SNRAccumulator::addTrace(int32_t k, const float* samples, int32_t count) {
    if (k < 0 || k >= num_classes_) return;
    int32_t n = std::min(count, num_samples_);
    double* s  = sum_[k].data();
    double* s2 = sum2_[k].data();
    for (int32_t i = 0; i < n; i++) {
        double v = static_cast<double>(samples[i]);
        s[i]  += v;
        s2[i] += v * v;
    }
    N_[k]++;
}

int64_t SNRAccumulator::countClass(int32_t k) const {
    return (k >= 0 && k < num_classes_) ? N_[k] : 0;
}

int64_t SNRAccumulator::totalTraces() const {
    return std::accumulate(N_.begin(), N_.end(), int64_t{0});
}

bool SNRAccumulator::compute(std::vector<float>& out, std::string& error) const {
    // Need at least 2 classes with >= 2 traces.
    int active = 0;
    for (int32_t k = 0; k < num_classes_; k++)
        if (N_[k] >= 2) active++;
    if (active < 2) {
        error = "Need at least 2 classes with >= 2 traces each (got " +
                std::to_string(active) + ").";
        return false;
    }

    int64_t N_total = totalTraces();
    double  N_d     = static_cast<double>(N_total);
    out.resize(num_samples_);

    for (int32_t s = 0; s < num_samples_; s++) {
        // Global mean
        double global_sum = 0.0;
        for (int32_t k = 0; k < num_classes_; k++)
            if (N_[k] > 0) global_sum += sum_[k][s];
        double global_mean = global_sum / N_d;

        // Signal: frequency-weighted variance of class means
        double signal = 0.0;
        // Noise: frequency-weighted mean of within-class sample variances
        double noise  = 0.0;

        for (int32_t k = 0; k < num_classes_; k++) {
            if (N_[k] < 1) continue;
            double nk   = static_cast<double>(N_[k]);
            double mean_k = sum_[k][s] / nk;
            double diff   = mean_k - global_mean;
            signal += nk * diff * diff;

            if (N_[k] >= 2) {
                // Unbiased sample variance for class k
                double var_k = (sum2_[k][s] - sum_[k][s] * mean_k) / (nk - 1.0);
                if (var_k < 0.0) var_k = 0.0;
                noise += nk * var_k;
            }
        }

        signal /= N_d;
        noise  /= N_d;

        out[s] = (noise > 0.0) ? static_cast<float>(signal / noise) : 0.0f;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Whole runs over a trace file. No widgets and nothing global: everything
// they read is a parameter, so they are safe on a worker thread
// (job_manager.h) and in trs-cli.
// ---------------------------------------------------------------------------

bool computeSNR(TrsFile* file,
                            const std::vector<std::shared_ptr<ITransform>>& pipeline,
                            int32_t first, int32_t count,
                            int64_t eff_first_sample, int64_t raw_ns,
                            int64_t effective_samples,
                            int32_t byte_idx, bool use_hw, bool use_sbox,
                            uint8_t key_byte, int32_t n_classes,
                            const std::function<bool(int64_t, int64_t)>& progress,
                            std::vector<float>& snr_out, int64_t& total_out,
                            int32_t& skipped_out, std::string& err)
{
    if (effective_samples <= 0) {
        err = "No samples are left after the pipeline: widen the sample range or change the pipeline.";
        return false;
    }
    const TrsHeader& h = file->header();
    SNRAccumulator acc(static_cast<int32_t>(effective_samples), n_classes);
    std::vector<float> trace_buf(static_cast<size_t>(peakCountForRaw(pipeline, raw_ns)));
    int32_t skipped = 0;

    static const int32_t HW_TABLE[256] = {
        0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4, 1,2,2,3,2,3,3,4,2,3,3,4,3,4,4,5,
        1,2,2,3,2,3,3,4,2,3,3,4,3,4,4,5, 2,3,3,4,3,4,4,5,3,4,4,5,4,5,5,6,
        1,2,2,3,2,3,3,4,2,3,3,4,3,4,4,5, 2,3,3,4,3,4,4,5,3,4,4,5,4,5,5,6,
        2,3,3,4,3,4,4,5,3,4,4,5,4,5,5,6, 3,4,4,5,4,5,5,6,4,5,5,6,5,6,6,7,
        1,2,2,3,2,3,3,4,2,3,3,4,3,4,4,5, 2,3,3,4,3,4,4,5,3,4,4,5,4,5,5,6,
        2,3,3,4,3,4,4,5,3,4,4,5,4,5,5,6, 3,4,4,5,4,5,5,6,4,5,5,6,5,6,6,7,
        2,3,3,4,3,4,4,5,3,4,4,5,4,5,5,6, 3,4,4,5,4,5,5,6,4,5,5,6,5,6,6,7,
        3,4,4,5,4,5,5,6,4,5,5,6,5,6,6,7, 4,5,5,6,5,6,6,7,5,6,6,7,6,7,7,8
    };
    static const uint8_t AES_SBOX[256] = {
        0x63,0x7c,0x77,0x7b,0xf2,0x6b,0x6f,0xc5,0x30,0x01,0x67,0x2b,0xfe,0xd7,0xab,0x76,
        0xca,0x82,0xc9,0x7d,0xfa,0x59,0x47,0xf0,0xad,0xd4,0xa2,0xaf,0x9c,0xa4,0x72,0xc0,
        0xb7,0xfd,0x93,0x26,0x36,0x3f,0xf7,0xcc,0x34,0xa5,0xe5,0xf1,0x71,0xd8,0x31,0x15,
        0x04,0xc7,0x23,0xc3,0x18,0x96,0x05,0x9a,0x07,0x12,0x80,0xe2,0xeb,0x27,0xb2,0x75,
        0x09,0x83,0x2c,0x1a,0x1b,0x6e,0x5a,0xa0,0x52,0x3b,0xd6,0xb3,0x29,0xe3,0x2f,0x84,
        0x53,0xd1,0x00,0xed,0x20,0xfc,0xb1,0x5b,0x6a,0xcb,0xbe,0x39,0x4a,0x4c,0x58,0xcf,
        0xd0,0xef,0xaa,0xfb,0x43,0x4d,0x33,0x85,0x45,0xf9,0x02,0x7f,0x50,0x3c,0x9f,0xa8,
        0x51,0xa3,0x40,0x8f,0x92,0x9d,0x38,0xf5,0xbc,0xb6,0xda,0x21,0x10,0xff,0xf3,0xd2,
        0xcd,0x0c,0x13,0xec,0x5f,0x97,0x44,0x17,0xc4,0xa7,0x7e,0x3d,0x64,0x5d,0x19,0x73,
        0x60,0x81,0x4f,0xdc,0x22,0x2a,0x90,0x88,0x46,0xee,0xb8,0x14,0xde,0x5e,0x0b,0xdb,
        0xe0,0x32,0x3a,0x0a,0x49,0x06,0x24,0x5c,0xc2,0xd3,0xac,0x62,0x91,0x95,0xe4,0x79,
        0xe7,0xc8,0x37,0x6d,0x8d,0xd5,0x4e,0xa9,0x6c,0x56,0xf4,0xea,0x65,0x7a,0xae,0x08,
        0xba,0x78,0x25,0x2e,0x1c,0xa6,0xb4,0xc6,0xe8,0xdd,0x74,0x1f,0x4b,0xbd,0x8b,0x8a,
        0x70,0x3e,0xb5,0x66,0x48,0x03,0xf6,0x0e,0x61,0x35,0x57,0xb9,0x86,0xc1,0x1d,0x9e,
        0xe1,0xf8,0x98,0x11,0x69,0xd9,0x8e,0x94,0x9b,0x1e,0x87,0xe9,0xce,0x55,0x28,0xdf,
        0x8c,0xa1,0x89,0x0d,0xbf,0xe6,0x42,0x68,0x41,0x99,0x2d,0x0f,0xb0,0x54,0xbb,0x16
    };

    for (int32_t ti = 0; ti < count; ti++) {
        if (progress && !progress(ti, count)) { err = "Cancelled."; return false; }

        int32_t src_idx  = first + ti;
        auto data_bytes  = file->readData(src_idx);
        if (byte_idx >= static_cast<int32_t>(data_bytes.size())) { skipped++; continue; }

        uint8_t  bval    = data_bytes[byte_idx];
        if (use_sbox) bval = AES_SBOX[bval ^ key_byte];
        int32_t  label   = use_hw ? HW_TABLE[bval] : static_cast<int32_t>(bval);

        const int64_t adj_start = eff_first_sample;
        std::fill(trace_buf.begin(), trace_buf.end(), 0.0f);
        if (adj_start < h.num_samples && adj_start + raw_ns > 0) {
            int64_t src_start = std::max<int64_t>(0, adj_start);
            int64_t src_end   = std::min<int64_t>(h.num_samples, adj_start + raw_ns);
            int64_t dst_off   = src_start - adj_start;
            int64_t got = file->readSamples(src_idx, src_start, src_end - src_start,
                                             trace_buf.data() + dst_off);
            if (got <= 0) { skipped++; continue; }
        }
        for (const auto& t : pipeline) t->reset();
        int64_t n_out = raw_ns;
        for (const auto& t : pipeline) n_out = t->apply(trace_buf.data(), n_out, 0);
        if (n_out != effective_samples) {
            err = "The pipeline gave " + std::to_string(n_out) + " samples instead of "
                + std::to_string(effective_samples) + ": widen the sample range or change the pipeline.";
            return false;
        }
        acc.addTrace(label, trace_buf.data(), static_cast<int32_t>(n_out));
    }

    std::string cerr;
    if (!acc.compute(snr_out, cerr)) { err = cerr; return false; }
    total_out   = acc.totalTraces();
    skipped_out = skipped;
    return true;
}

bool computeStaticSNR(TrsFile* file,
                                  const std::vector<std::shared_ptr<ITransform>>& pipeline,
                                  int32_t first, int32_t count,
                                  int64_t eff_first_sample, int64_t raw_ns,
                                  int64_t effective_samples,
                                  const std::function<bool(int64_t, int64_t)>& progress,
                                  std::vector<float>& snr_out, int64_t& total_out,
                                  std::string& err)
{
    if (effective_samples <= 0) {
        err = "No samples are left after the pipeline: widen the sample range or change the pipeline.";
        return false;
    }
    const TrsHeader& h = file->header();
    std::vector<double> sum(static_cast<size_t>(effective_samples), 0.0);
    std::vector<double> sum2(static_cast<size_t>(effective_samples), 0.0);
    int64_t N = 0;

    std::vector<float> trace_buf(static_cast<size_t>(peakCountForRaw(pipeline, raw_ns)));

    for (int32_t ti = 0; ti < count; ti++) {
        if (progress && !progress(ti, count)) { err = "Cancelled."; return false; }

        int32_t src_idx = first + ti;
        std::fill(trace_buf.begin(), trace_buf.end(), 0.0f);
        const int64_t adj_start = eff_first_sample;
        if (adj_start < h.num_samples && adj_start + raw_ns > 0) {
            int64_t src_start = std::max<int64_t>(0, adj_start);
            int64_t src_end   = std::min<int64_t>(h.num_samples, adj_start + raw_ns);
            int64_t dst_off   = src_start - adj_start;
            int64_t got = file->readSamples(src_idx, src_start, src_end - src_start,
                                             trace_buf.data() + dst_off);
            if (got <= 0) continue;
        }
        for (const auto& t : pipeline) t->reset();
        int64_t n_out = raw_ns;
        for (const auto& t : pipeline) n_out = t->apply(trace_buf.data(), n_out, 0);
        if (n_out != effective_samples) {
            err = "The pipeline gave " + std::to_string(n_out) + " samples instead of "
                + std::to_string(effective_samples) + ": widen the sample range or change the pipeline.";
            return false;
        }

        for (int64_t s = 0; s < n_out; s++) {
            double v = static_cast<double>(trace_buf[s]);
            sum[s]  += v;
            sum2[s] += v * v;
        }
        N++;
    }

    if (N < 2) { err = "Need at least 2 traces."; return false; }

    snr_out.assign(static_cast<size_t>(effective_samples), 0.0f);
    const double nd = static_cast<double>(N);
    for (int64_t s = 0; s < effective_samples; s++) {
        double mean = sum[s] / nd;
        double var  = (sum2[s] - sum[s] * mean) / (nd - 1.0);
        if (var < 0.0) var = 0.0;
        double sigma = std::sqrt(var);
        snr_out[s] = (sigma > 0.0) ? static_cast<float>(std::abs(mean) / sigma) : 0.0f;
    }
    total_out = N;
    return true;
}
