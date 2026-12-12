#pragma once
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace neuro {

// Thread-safe resource accounting for FLOPs (MACs*2), active spikes/neurons, and bytes.
struct ResourceTracker {
    std::atomic<uint64_t> active_flops{0};
    std::atomic<uint64_t> dense_equivalent_flops{0};
    std::atomic<uint64_t> active_units{0};
    std::atomic<uint64_t> total_units{0};
    std::atomic<uint64_t> bus_messages{0};

    void reset() {
        active_flops.store(0, std::memory_order_relaxed);
        dense_equivalent_flops.store(0, std::memory_order_relaxed);
        active_units.store(0, std::memory_order_relaxed);
        total_units.store(0, std::memory_order_relaxed);
        bus_messages.store(0, std::memory_order_relaxed);
    }

    void record_compute(uint64_t actual_flops, uint64_t dense_flops,
                        uint64_t act_u, uint64_t tot_u) {
        active_flops.fetch_add(actual_flops, std::memory_order_relaxed);
        dense_equivalent_flops.fetch_add(dense_flops, std::memory_order_relaxed);
        active_units.fetch_add(act_u, std::memory_order_relaxed);
        total_units.fetch_add(tot_u, std::memory_order_relaxed);
    }

    double sparsity_ratio() const {
        uint64_t tot = total_units.load(std::memory_order_relaxed);
        if (tot == 0) return 0.0;
        uint64_t act = active_units.load(std::memory_order_relaxed);
        return 1.0 - static_cast<double>(act) / static_cast<double>(tot);
    }

    double compute_savings_ratio() const {
        uint64_t dense = dense_equivalent_flops.load(std::memory_order_relaxed);
        if (dense == 0) return 0.0;
        uint64_t act = active_flops.load(std::memory_order_relaxed);
        if (act >= dense) return 0.0;
        return 1.0 - static_cast<double>(act) / static_cast<double>(dense);
    }
};

using Vec = std::vector<float>;

// Per-run weight-initialisation salt (0 reproduces the original single-seed run).
inline uint32_t& init_seed_salt() {
    thread_local uint32_t salt = 0;
    return salt;
}

inline std::mt19937& global_rng(uint32_t seed = 42) {
    thread_local std::mt19937 rng(seed);
    return rng;
}

inline Vec zeros(size_t n) { return Vec(n, 0.0f); }

inline float dot_vec(const Vec& a, const Vec& b) {
    size_t n = std::min(a.size(), b.size());
    float s = 0.0f;
    for (size_t i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}

inline float l2_norm(const Vec& a) {
    return std::sqrt(std::max(1e-12f, dot_vec(a, a)));
}

inline Vec normalize_vec(const Vec& a) {
    float n = l2_norm(a);
    Vec out(a.size());
    for (size_t i = 0; i < a.size(); ++i) out[i] = a[i] / n;
    return out;
}

inline float cosine_sim(const Vec& a, const Vec& b) {
    return dot_vec(a, b) / (l2_norm(a) * l2_norm(b));
}

inline Vec add_vec(const Vec& a, const Vec& b, float scale_b = 1.0f) {
    size_t n = std::min(a.size(), b.size());
    Vec out(n);
    for (size_t i = 0; i < n; ++i) out[i] = a[i] + scale_b * b[i];
    return out;
}

inline Vec concat_vec(const Vec& a, const Vec& b) {
    Vec out;
    out.reserve(a.size() + b.size());
    out.insert(out.end(), a.begin(), a.end());
    out.insert(out.end(), b.begin(), b.end());
    return out;
}

inline Vec softmax_vec(const Vec& logits, float temperature = 1.0f) {
    if (logits.empty()) return {};
    float max_v = *std::max_element(logits.begin(), logits.end());
    Vec probs(logits.size());
    float sum = 0.0f;
    float inv_t = 1.0f / std::max(1e-4f, temperature);
    for (size_t i = 0; i < logits.size(); ++i) {
        probs[i] = std::exp(std::clamp((logits[i] - max_v) * inv_t, -30.0f, 30.0f));
        sum += probs[i];
    }
    for (float& p : probs) p /= std::max(1e-12f, sum);
    return probs;
}

inline float shannon_entropy(const Vec& probs) {
    float h = 0.0f;
    for (float p : probs) {
        if (p > 1e-8f) h -= p * std::log(p);
    }
    return h;
}

// k-Winners-Take-All (k-WTA) sparse activation (engineering analogy to cortical lateral inhibition)
inline Vec kwta_sparse(const Vec& x, float active_fraction, Vec* mask_out = nullptr,
                       ResourceTracker* tracker = nullptr) {
    if (x.empty()) return {};
    size_t n = x.size();
    size_t k = std::max<size_t>(1, static_cast<size_t>(std::round(n * std::clamp(active_fraction, 0.05f, 1.0f))));
    if (k >= n) {
        if (mask_out) mask_out->assign(n, 1.0f);
        if (tracker) tracker->record_compute(n, n, n, n);
        return x;
    }
    std::vector<size_t> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                      [&](size_t a, size_t b) { return std::fabs(x[a]) > std::fabs(x[b]); });
    Vec out(n, 0.0f);
    if (mask_out) mask_out->assign(n, 0.0f);
    for (size_t i = 0; i < k; ++i) {
        out[idx[i]] = x[idx[i]];
        if (mask_out) (*mask_out)[idx[i]] = 1.0f;
    }
    if (tracker) tracker->record_compute(k, n, k, n);
    return out;
}

// Symmetric INT8 Quantizer for Linear Weights & Activations (4x weight memory reduction vs FP32)
struct QuantizedMatrixINT8 {
    size_t out_dim{0};
    size_t in_dim{0};
    float weight_scale{1.0f};
    std::vector<int8_t> q_weights;
    Vec bias;

    void quantize_from(const Vec& fp32_weights, const Vec& fp32_bias, size_t out_d, size_t in_d) {
        out_dim = out_d;
        in_dim = in_d;
        bias = fp32_bias;
        float max_abs = 1e-7f;
        for (float w : fp32_weights) max_abs = std::max(max_abs, std::fabs(w));
        weight_scale = max_abs / 127.0f;
        q_weights.resize(fp32_weights.size());
        for (size_t i = 0; i < fp32_weights.size(); ++i) {
            int q = static_cast<int>(std::round(fp32_weights[i] / weight_scale));
            q_weights[i] = static_cast<int8_t>(std::clamp(q, -127, 127));
        }
    }

    Vec forward_int8(const Vec& x, ResourceTracker* tracker = nullptr) const {
        float max_x = 1e-7f;
        size_t non_zero_in = 0;
        for (float v : x) {
            float av = std::fabs(v);
            if (av > 1e-6f) ++non_zero_in;
            max_x = std::max(max_x, av);
        }
        float x_scale = max_x / 127.0f;
        std::vector<int8_t> qx(in_dim, 0);
        for (size_t j = 0; j < in_dim && j < x.size(); ++j) {
            int q = static_cast<int>(std::round(x[j] / x_scale));
            qx[j] = static_cast<int8_t>(std::clamp(q, -127, 127));
        }

        Vec out(out_dim, 0.0f);
        float combined_scale = weight_scale * x_scale;
        for (size_t i = 0; i < out_dim; ++i) {
            int32_t acc = 0;
            const int8_t* row = &q_weights[i * in_dim];
            for (size_t j = 0; j < in_dim; ++j) {
                if (qx[j] != 0) {
                    acc += static_cast<int32_t>(row[j]) * static_cast<int32_t>(qx[j]);
                }
            }
            out[i] = static_cast<float>(acc) * combined_scale + bias[i];
        }
        if (tracker) {
            // Count raw sparse integer MAC operations (no energy-weighting factor; INT8 savings are
            // reported separately via parameter memory, not by discounting op counts).
            uint64_t dense_flops = 2ULL * out_dim * in_dim;
            uint64_t actual_flops = 2ULL * out_dim * non_zero_in;
            tracker->record_compute(actual_flops, dense_flops, out_dim, out_dim);
        }
        return out;
    }

    size_t memory_bytes() const {
        return q_weights.size() * sizeof(int8_t) + bias.size() * sizeof(float) + sizeof(float);
    }
};

} // namespace neuro
