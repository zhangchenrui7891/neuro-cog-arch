#pragma once
#include "tensor.hpp"
#include <memory>

namespace neuro {

// Trainable Linear Layer with Adam, EWC synaptic consolidation, Oja Hebbian plasticity, and INT8 mode
class LinearLayer {
public:
    size_t in_dim{0};
    size_t out_dim{0};
    Vec W;       // [out_dim * in_dim]
    Vec b;       // [out_dim]
    Vec dW, db;
    Vec mW, vW, mb, vb;
    uint64_t step_t{0};

    // Elastic Weight Consolidation (EWC) anchor & diagonal Fisher information
    Vec ewc_anchor_W, ewc_anchor_b;
    Vec ewc_fisher_W, ewc_fisher_b;
    bool has_ewc_anchor{false};

    // INT8 Quantized shadow copy
    QuantizedMatrixINT8 q_mat;
    bool quantized_mode{false};

    // Cached last input & output for backprop and local Hebbian updates
    Vec last_x;
    Vec last_y;

    LinearLayer() = default;
    LinearLayer(size_t in_d, size_t out_d, uint32_t seed_offset = 0) {
        init(in_d, out_d, seed_offset);
    }

    void init(size_t in_d, size_t out_d, uint32_t seed_offset = 0) {
        in_dim = in_d;
        out_dim = out_d;
        W.resize(out_dim * in_dim);
        b.assign(out_dim, 0.0f);
        dW.assign(out_dim * in_dim, 0.0f);
        db.assign(out_dim, 0.0f);
        mW.assign(out_dim * in_dim, 0.0f);
        vW.assign(out_dim * in_dim, 0.0f);
        mb.assign(out_dim, 0.0f);
        vb.assign(out_dim, 0.0f);
        ewc_fisher_W.assign(out_dim * in_dim, 0.0f);
        ewc_fisher_b.assign(out_dim, 0.0f);

        std::mt19937 rng(1337 + seed_offset + static_cast<uint32_t>(in_d * 31 + out_d) + 7919u * init_seed_salt());
        float limit = std::sqrt(6.0f / static_cast<float>(in_dim + out_dim));
        std::uniform_real_distribution<float> dist(-limit, limit);
        for (float& w : W) w = dist(rng);
    }

    void sync_int8() {
        q_mat.quantize_from(W, b, out_dim, in_dim);
    }

    void set_quantized(bool enable) {
        quantized_mode = enable;
        if (enable) sync_int8();
    }

    Vec forward(const Vec& x, ResourceTracker* tracker = nullptr) {
        last_x = x;
        if (last_x.size() < in_dim) last_x.resize(in_dim, 0.0f);
        if (quantized_mode) {
            last_y = q_mat.forward_int8(last_x, tracker);
            return last_y;
        }
        last_y.assign(out_dim, 0.0f);
        size_t active_in = 0;
        for (size_t j = 0; j < in_dim; ++j) {
            if (std::fabs(last_x[j]) > 1e-7f) ++active_in;
        }
        for (size_t i = 0; i < out_dim; ++i) {
            float sum = b[i];
            const float* row = &W[i * in_dim];
            for (size_t j = 0; j < in_dim; ++j) {
                sum += row[j] * last_x[j];
            }
            last_y[i] = sum;
        }
        if (tracker) {
            uint64_t dense = 2ULL * out_dim * in_dim;
            uint64_t actual = 2ULL * out_dim * active_in;
            tracker->record_compute(actual, dense, out_dim, out_dim);
        }
        return last_y;
    }

    Vec backward(const Vec& grad_out) {
        Vec grad_in(in_dim, 0.0f);
        for (size_t i = 0; i < out_dim && i < grad_out.size(); ++i) {
            float g = std::clamp(grad_out[i], -10.0f, 10.0f);
            db[i] += g;
            float* drow = &dW[i * in_dim];
            const float* row = &W[i * in_dim];
            for (size_t j = 0; j < in_dim; ++j) {
                drow[j] += g * last_x[j];
                grad_in[j] += row[j] * g;
            }
        }
        return grad_in;
    }

    // Three-factor modulated Oja's Hebbian rule: dW_ij = lr * mod * y_i * (x_j - y_i * W_ij)
    void hebbian_oja_step(float lr_hebb, float neuromodulator = 1.0f) {
        if (last_x.size() < in_dim || last_y.size() < out_dim) return;
        float eff = std::clamp(lr_hebb * neuromodulator, -0.02f, 0.02f);
        if (std::fabs(eff) < 1e-8f) return;
        for (size_t i = 0; i < out_dim; ++i) {
            float yi = std::tanh(last_y[i]);
            float* row = &W[i * in_dim];
            for (size_t j = 0; j < in_dim; ++j) {
                float xj = last_x[j];
                row[j] += eff * yi * (xj - yi * row[j]);
            }
        }
        if (quantized_mode) sync_int8();
    }

    void accumulate_fisher() {
        for (size_t k = 0; k < W.size(); ++k) {
            ewc_fisher_W[k] = 0.95f * ewc_fisher_W[k] + 0.05f * (dW[k] * dW[k]);
        }
        for (size_t i = 0; i < b.size(); ++i) {
            ewc_fisher_b[i] = 0.95f * ewc_fisher_b[i] + 0.05f * (db[i] * db[i]);
        }
    }

    void consolidate_ewc_anchor() {
        ewc_anchor_W = W;
        ewc_anchor_b = b;
        has_ewc_anchor = true;
    }

    void adam_step(float lr, float ewc_lambda = 0.0f, float weight_decay = 1e-5f) {
        ++step_t;
        float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
        float bc1 = 1.0f - std::pow(b1, static_cast<float>(step_t));
        float bc2 = 1.0f - std::pow(b2, static_cast<float>(step_t));

        for (size_t k = 0; k < W.size(); ++k) {
            float g = dW[k] + weight_decay * W[k];
            if (has_ewc_anchor && ewc_lambda > 0.0f) {
                g += ewc_lambda * ewc_fisher_W[k] * (W[k] - ewc_anchor_W[k]);
            }
            g = std::clamp(g, -5.0f, 5.0f);
            mW[k] = b1 * mW[k] + (1.0f - b1) * g;
            vW[k] = b2 * vW[k] + (1.0f - b2) * g * g;
            float mh = mW[k] / bc1;
            float vh = vW[k] / bc2;
            W[k] -= lr * mh / (std::sqrt(vh) + eps);
            dW[k] = 0.0f;
        }
        for (size_t i = 0; i < b.size(); ++i) {
            float g = db[i];
            if (has_ewc_anchor && ewc_lambda > 0.0f) {
                g += ewc_lambda * ewc_fisher_b[i] * (b[i] - ewc_anchor_b[i]);
            }
            g = std::clamp(g, -5.0f, 5.0f);
            mb[i] = b1 * mb[i] + (1.0f - b1) * g;
            vb[i] = b2 * vb[i] + (1.0f - b2) * g * g;
            b[i] -= lr * (mb[i] / bc1) / (std::sqrt(vb[i] / bc2) + eps);
            db[i] = 0.0f;
        }
        if (quantized_mode) sync_int8();
    }

    size_t memory_bytes() const {
        if (quantized_mode) return q_mat.memory_bytes();
        return (W.size() + b.size()) * sizeof(float);
    }
};

// Trainable 2D Convolutional Layer (valid/same-padded 3x3 conv + ReLU + 2x2 MaxPool)
class Conv2DLayer {
public:
    size_t in_c{1}, in_h{8}, in_w{8};
    size_t out_c{8}, k_size{3};
    size_t pool_h{4}, pool_w{4};
    Vec kernels; // [out_c * in_c * k_size * k_size]
    Vec bias;    // [out_c]
    Vec dK, db, mK, vK, mb, vb;
    uint64_t step_t{0};

    Vec last_input;
    Vec last_conv_pre; // [out_c * in_h * in_w]
    std::vector<size_t> max_indices;

    Conv2DLayer() = default;
    Conv2DLayer(size_t ic, size_t ih, size_t iw, size_t oc, size_t ks = 3, uint32_t seed = 11) {
        init(ic, ih, iw, oc, ks, seed);
    }

    void init(size_t ic, size_t ih, size_t iw, size_t oc, size_t ks = 3, uint32_t seed = 11) {
        in_c = ic; in_h = ih; in_w = iw; out_c = oc; k_size = ks;
        pool_h = ih / 2; pool_w = iw / 2;
        size_t k_tot = out_c * in_c * k_size * k_size;
        kernels.resize(k_tot);
        bias.assign(out_c, 0.0f);
        dK.assign(k_tot, 0.0f);
        db.assign(out_c, 0.0f);
        mK.assign(k_tot, 0.0f);
        vK.assign(k_tot, 0.0f);
        mb.assign(out_c, 0.0f);
        vb.assign(out_c, 0.0f);

        std::mt19937 rng(seed + 7919u * init_seed_salt());
        float stdv = std::sqrt(2.0f / static_cast<float>(in_c * k_size * k_size));
        std::normal_distribution<float> dist(0.0f, stdv);
        for (float& w : kernels) w = dist(rng);
    }

    size_t output_size() const { return out_c * pool_h * pool_w; }

    // spatial_mask optional [in_h * in_w] salience gain/skip mask from SN
    Vec forward(const Vec& input, const Vec* spatial_mask = nullptr, ResourceTracker* tracker = nullptr) {
        last_input = input;
        last_input.resize(in_c * in_h * in_w, 0.0f);
        last_conv_pre.assign(out_c * in_h * in_w, 0.0f);
        int pad = static_cast<int>(k_size / 2);
        uint64_t active_sites = 0;

        for (size_t h = 0; h < in_h; ++h) {
            for (size_t w = 0; w < in_w; ++w) {
                float gain = 1.0f;
                if (spatial_mask && (h * in_w + w) < spatial_mask->size()) {
                    gain = (*spatial_mask)[h * in_w + w];
                }
                if (gain < 0.05f) continue; // Cold-zone spatial skip!
                ++active_sites;
                for (size_t oc = 0; oc < out_c; ++oc) {
                    float sum = bias[oc];
                    for (size_t ic = 0; ic < in_c; ++ic) {
                        for (size_t kh = 0; kh < k_size; ++kh) {
                            int ih_idx = static_cast<int>(h) + static_cast<int>(kh) - pad;
                            if (ih_idx < 0 || ih_idx >= static_cast<int>(in_h)) continue;
                            for (size_t kw = 0; kw < k_size; ++kw) {
                                int iw_idx = static_cast<int>(w) + static_cast<int>(kw) - pad;
                                if (iw_idx < 0 || iw_idx >= static_cast<int>(in_w)) continue;
                                size_t k_idx = ((oc * in_c + ic) * k_size + kh) * k_size + kw;
                                size_t x_idx = (ic * in_h + static_cast<size_t>(ih_idx)) * in_w + static_cast<size_t>(iw_idx);
                                sum += kernels[k_idx] * last_input[x_idx];
                            }
                        }
                    }
                    last_conv_pre[(oc * in_h + h) * in_w + w] = sum * gain;
                }
            }
        }

        // ReLU + 2x2 MaxPool
        Vec pooled(out_c * pool_h * pool_w, 0.0f);
        max_indices.assign(out_c * pool_h * pool_w, 0);
        for (size_t oc = 0; oc < out_c; ++oc) {
            for (size_t ph = 0; ph < pool_h; ++ph) {
                for (size_t pw = 0; pw < pool_w; ++pw) {
                    float best = 0.0f;
                    size_t best_idx = (oc * in_h + ph * 2) * in_w + pw * 2;
                    for (size_t dh = 0; dh < 2; ++dh) {
                        for (size_t dw = 0; dw < 2; ++dw) {
                            size_t idx = (oc * in_h + (ph * 2 + dh)) * in_w + (pw * 2 + dw);
                            float val = std::max(0.0f, last_conv_pre[idx]);
                            if (val > best) {
                                best = val;
                                best_idx = idx;
                            }
                        }
                    }
                    size_t p_idx = (oc * pool_h + ph) * pool_w + pw;
                    pooled[p_idx] = best;
                    max_indices[p_idx] = best_idx;
                }
            }
        }
        if (tracker) {
            uint64_t per_site = 2ULL * out_c * in_c * k_size * k_size;
            tracker->record_compute(active_sites * per_site, (in_h * in_w) * per_site,
                                    active_sites * out_c, in_h * in_w * out_c);
        }
        return pooled;
    }

    Vec backward(const Vec& grad_pooled) {
        Vec grad_conv(out_c * in_h * in_w, 0.0f);
        for (size_t p = 0; p < grad_pooled.size() && p < max_indices.size(); ++p) {
            size_t idx = max_indices[p];
            if (last_conv_pre[idx] > 0.0f) {
                grad_conv[idx] += grad_pooled[p];
            }
        }
        Vec grad_in(in_c * in_h * in_w, 0.0f);
        int pad = static_cast<int>(k_size / 2);
        for (size_t oc = 0; oc < out_c; ++oc) {
            for (size_t h = 0; h < in_h; ++h) {
                for (size_t w = 0; w < in_w; ++w) {
                    float g = grad_conv[(oc * in_h + h) * in_w + w];
                    if (std::fabs(g) < 1e-9f) continue;
                    db[oc] += g;
                    for (size_t ic = 0; ic < in_c; ++ic) {
                        for (size_t kh = 0; kh < k_size; ++kh) {
                            int ih_idx = static_cast<int>(h) + static_cast<int>(kh) - pad;
                            if (ih_idx < 0 || ih_idx >= static_cast<int>(in_h)) continue;
                            for (size_t kw = 0; kw < k_size; ++kw) {
                                int iw_idx = static_cast<int>(w) + static_cast<int>(kw) - pad;
                                if (iw_idx < 0 || iw_idx >= static_cast<int>(in_w)) continue;
                                size_t k_idx = ((oc * in_c + ic) * k_size + kh) * k_size + kw;
                                size_t x_idx = (ic * in_h + static_cast<size_t>(ih_idx)) * in_w + static_cast<size_t>(iw_idx);
                                dK[k_idx] += g * last_input[x_idx];
                                grad_in[x_idx] += kernels[k_idx] * g;
                            }
                        }
                    }
                }
            }
        }
        return grad_in;
    }

    void adam_step(float lr) {
        ++step_t;
        float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
        float bc1 = 1.0f - std::pow(b1, static_cast<float>(step_t));
        float bc2 = 1.0f - std::pow(b2, static_cast<float>(step_t));
        for (size_t k = 0; k < kernels.size(); ++k) {
            float g = std::clamp(dK[k], -5.0f, 5.0f);
            mK[k] = b1 * mK[k] + (1.0f - b1) * g;
            vK[k] = b2 * vK[k] + (1.0f - b2) * g * g;
            kernels[k] -= lr * (mK[k] / bc1) / (std::sqrt(vK[k] / bc2) + eps);
            dK[k] = 0.0f;
        }
        for (size_t i = 0; i < bias.size(); ++i) {
            float g = std::clamp(db[i], -5.0f, 5.0f);
            mb[i] = b1 * mb[i] + (1.0f - b1) * g;
            vb[i] = b2 * vb[i] + (1.0f - b2) * g * g;
            bias[i] -= lr * (mb[i] / bc1) / (std::sqrt(vb[i] / bc2) + eps);
            db[i] = 0.0f;
        }
    }

    size_t memory_bytes() const { return (kernels.size() + bias.size()) * sizeof(float); }
};

// Leaky Integrate-and-Fire (LIF) Spiking Neural Layer with Surrogate Gradient & STDP
class LIFSpikingLayer {
public:
    size_t in_dim{0}, out_dim{0}, time_steps{4};
    float beta{0.75f};
    float v_th{0.25f};
    LinearLayer syn;
    std::vector<Vec> v_hist;
    std::vector<Vec> s_hist;
    Vec last_rate;

    LIFSpikingLayer() = default;
    LIFSpikingLayer(size_t in_d, size_t out_d, size_t T = 4, uint32_t seed = 23)
        : in_dim(in_d), out_dim(out_d), time_steps(T), syn(in_d, out_d, seed) {}

    Vec forward(const Vec& x, ResourceTracker* tracker = nullptr) {
        v_hist.assign(time_steps, Vec(out_dim, 0.0f));
        s_hist.assign(time_steps, Vec(out_dim, 0.0f));
        last_rate.assign(out_dim, 0.0f);
        Vec cur = syn.forward(x, tracker);
        Vec v(out_dim, 0.0f);
        uint64_t total_spikes = 0;

        for (size_t t = 0; t < time_steps; ++t) {
            float phase_scale = 0.85f + 0.1f * static_cast<float>(t);
            for (size_t i = 0; i < out_dim; ++i) {
                float prev_s = (t > 0) ? s_hist[t - 1][i] : 0.0f;
                v[i] = beta * v[i] * (1.0f - prev_s) + cur[i] * phase_scale;
                v_hist[t][i] = v[i];
                float spk = (v[i] >= v_th) ? 1.0f : 0.0f;
                s_hist[t][i] = spk;
                last_rate[i] += spk / static_cast<float>(time_steps);
                if (spk > 0.5f) ++total_spikes;
            }
        }
        if (tracker) {
            tracker->record_compute(total_spikes * 2, time_steps * out_dim * 2,
                                    total_spikes, time_steps * out_dim);
        }
        return last_rate;
    }

    // Surrogate gradient BPTT + optional local STDP trace update
    Vec backward(const Vec& grad_rate, bool apply_stdp = true, float stdp_lr = 1e-4f) {
        Vec d_cur(out_dim, 0.0f);
        Vec dv_next(out_dim, 0.0f);
        const float alpha = 3.0f; // fast-sigmoid steepness

        for (int t = static_cast<int>(time_steps) - 1; t >= 0; --t) {
            float phase_scale = 0.85f + 0.1f * static_cast<float>(t);
            for (size_t i = 0; i < out_dim; ++i) {
                float ds = grad_rate[i] / static_cast<float>(time_steps) - beta * dv_next[i] * v_hist[t][i];
                float diff = std::fabs(v_hist[t][i] - v_th);
                float surr = 1.0f / ((1.0f + alpha * diff) * (1.0f + alpha * diff));
                float dv = ds * surr + dv_next[i] * beta * (1.0f - s_hist[t][i]);
                d_cur[i] += dv * phase_scale;
                dv_next[i] = dv;
            }
        }

        if (apply_stdp && syn.last_x.size() >= in_dim) {
            for (size_t i = 0; i < out_dim; ++i) {
                float post = last_rate[i];
                if (post < 1e-4f) continue;
                float* row = &syn.W[i * in_dim];
                for (size_t j = 0; j < in_dim; ++j) {
                    float pre = std::tanh(syn.last_x[j]);
                    row[j] += stdp_lr * (post * pre - 0.1f * post * post * row[j]);
                }
            }
        }
        return syn.backward(d_cur);
    }

    void adam_step(float lr) { syn.adam_step(lr); }
    void set_quantized(bool q) { syn.set_quantized(q); }
    size_t memory_bytes() const { return syn.memory_bytes(); }
};

struct TransformerStepCache {
    std::vector<Vec> last_tokens;
    std::vector<Vec> Q, K, V;
    std::vector<std::vector<Vec>> attn_weights;
    std::vector<Vec> attn_concat;
    std::vector<Vec> mid_tokens;
    std::vector<float> mid_inv_rms;
    std::vector<Vec> ffn_hidden;
    std::vector<Vec> out_tokens;
    std::vector<float> out_inv_rms;
};

// Multi-Head Self-Attention Transformer Block operating on S tokens of dimension D
// Supports Weight-Sharing across recursive steps (Universal Transformer paradigm)
class TransformerBlock {
public:
    size_t num_tokens{4};
    size_t d_model{16};
    size_t num_heads{4};
    size_t head_dim{4};

    LinearLayer Wq, Wk, Wv, Wo;
    LinearLayer ffn1, ffn2;
    TransformerStepCache last_cache;

    TransformerBlock() = default;
    TransformerBlock(size_t tokens, size_t dim, size_t heads = 4, uint32_t seed = 101) {
        init(tokens, dim, heads, seed);
    }

    void init(size_t tokens, size_t dim, size_t heads = 4, uint32_t seed = 101) {
        num_tokens = tokens;
        d_model = dim;
        num_heads = heads;
        head_dim = dim / heads;
        Wq.init(dim, dim, seed + 1);
        Wk.init(dim, dim, seed + 2);
        Wv.init(dim, dim, seed + 3);
        Wo.init(dim, dim, seed + 4);
        ffn1.init(dim, dim * 2, seed + 5);
        ffn2.init(dim * 2, dim, seed + 6);
    }

    static Vec rms_norm(const Vec& x, float* inv_rms_out) {
        float ms = 0.0f;
        for (float v : x) ms += v * v;
        ms /= static_cast<float>(x.size());
        float inv_rms = 1.0f / std::sqrt(ms + 1e-5f);
        if (inv_rms_out) *inv_rms_out = inv_rms;
        Vec out(x.size());
        for (size_t i = 0; i < x.size(); ++i) out[i] = x[i] * inv_rms;
        return out;
    }

    static Vec rms_norm_backward(const Vec& grad_y, const Vec& y, float inv_rms) {
        float dot_gy = 0.0f;
        for (size_t i = 0; i < y.size(); ++i) dot_gy += grad_y[i] * y[i];
        dot_gy /= static_cast<float>(y.size());
        Vec gx(y.size());
        for (size_t i = 0; i < y.size(); ++i) {
            gx[i] = inv_rms * (grad_y[i] - y[i] * dot_gy);
        }
        return gx;
    }

    Vec forward_with_cache(const Vec& flat_in, TransformerStepCache& cache,
                           ResourceTracker* tracker = nullptr) {
        Vec padded = flat_in;
        padded.resize(num_tokens * d_model, 0.0f);
        cache.last_tokens.assign(num_tokens, Vec(d_model, 0.0f));
        cache.Q.resize(num_tokens); cache.K.resize(num_tokens); cache.V.resize(num_tokens);

        for (size_t s = 0; s < num_tokens; ++s) {
            for (size_t d = 0; d < d_model; ++d) cache.last_tokens[s][d] = padded[s * d_model + d];
            cache.Q[s] = Wq.forward(cache.last_tokens[s], tracker);
            cache.K[s] = Wk.forward(cache.last_tokens[s], tracker);
            cache.V[s] = Wv.forward(cache.last_tokens[s], tracker);
        }

        cache.attn_weights.assign(num_heads, std::vector<Vec>(num_tokens, Vec(num_tokens, 0.0f)));
        cache.attn_concat.assign(num_tokens, Vec(d_model, 0.0f));
        float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

        for (size_t h = 0; h < num_heads; ++h) {
            size_t offset = h * head_dim;
            for (size_t s = 0; s < num_tokens; ++s) {
                Vec scores(num_tokens, 0.0f);
                for (size_t sp = 0; sp < num_tokens; ++sp) {
                    float dot = 0.0f;
                    for (size_t d = 0; d < head_dim; ++d) {
                        dot += cache.Q[s][offset + d] * cache.K[sp][offset + d];
                    }
                    scores[sp] = dot * scale;
                }
                cache.attn_weights[h][s] = softmax_vec(scores);
                for (size_t sp = 0; sp < num_tokens; ++sp) {
                    float a = cache.attn_weights[h][s][sp];
                    for (size_t d = 0; d < head_dim; ++d) {
                        cache.attn_concat[s][offset + d] += a * cache.V[sp][offset + d];
                    }
                }
            }
        }
        if (tracker) {
            uint64_t attn_flops = 4ULL * num_heads * num_tokens * num_tokens * head_dim;
            tracker->record_compute(attn_flops, attn_flops, num_tokens * d_model, num_tokens * d_model);
        }

        cache.mid_tokens.resize(num_tokens);
        cache.mid_inv_rms.resize(num_tokens);
        cache.ffn_hidden.resize(num_tokens);
        cache.out_tokens.resize(num_tokens);
        cache.out_inv_rms.resize(num_tokens);
        Vec flat_out(num_tokens * d_model, 0.0f);

        for (size_t s = 0; s < num_tokens; ++s) {
            Vec proj = Wo.forward(cache.attn_concat[s], tracker);
            cache.mid_tokens[s] = rms_norm(add_vec(cache.last_tokens[s], proj), &cache.mid_inv_rms[s]);
            Vec h1 = ffn1.forward(cache.mid_tokens[s], tracker);
            for (float& v : h1) v = (v > 0.0f) ? v : 0.05f * v;
            cache.ffn_hidden[s] = h1;
            Vec h2 = ffn2.forward(h1, tracker);
            cache.out_tokens[s] = rms_norm(add_vec(cache.mid_tokens[s], h2), &cache.out_inv_rms[s]);
            for (size_t d = 0; d < d_model; ++d) flat_out[s * d_model + d] = cache.out_tokens[s][d];
        }
        return flat_out;
    }

    Vec forward(const Vec& flat_in, ResourceTracker* tracker = nullptr) {
        return forward_with_cache(flat_in, last_cache, tracker);
    }

    Vec backward_with_cache(const Vec& grad_flat_out, const TransformerStepCache& cache) {
        std::vector<Vec> d_pre_mid(num_tokens, Vec(d_model, 0.0f));
        std::vector<Vec> d_concat(num_tokens, Vec(d_model, 0.0f));

        for (size_t s = 0; s < num_tokens; ++s) {
            Vec g_out_norm(d_model, 0.0f);
            for (size_t d = 0; d < d_model; ++d) g_out_norm[d] = grad_flat_out[s * d_model + d];

            Vec g_pre_out = rms_norm_backward(g_out_norm, cache.out_tokens[s], cache.out_inv_rms[s]);

            ffn2.last_x = cache.ffn_hidden[s];
            Vec d_h1 = ffn2.backward(g_pre_out);
            for (size_t i = 0; i < d_h1.size(); ++i) {
                d_h1[i] *= (cache.ffn_hidden[s][i] > 0.0f) ? 1.0f : 0.05f;
            }
            ffn1.last_x = cache.mid_tokens[s];
            Vec d_ffn_in = ffn1.backward(d_h1);
            Vec d_mid_norm = add_vec(g_pre_out, d_ffn_in);

            d_pre_mid[s] = rms_norm_backward(d_mid_norm, cache.mid_tokens[s], cache.mid_inv_rms[s]);

            Wo.last_x = cache.attn_concat[s];
            d_concat[s] = Wo.backward(d_pre_mid[s]);
        }

        std::vector<Vec> dQ(num_tokens, Vec(d_model, 0.0f));
        std::vector<Vec> dK(num_tokens, Vec(d_model, 0.0f));
        std::vector<Vec> dV(num_tokens, Vec(d_model, 0.0f));
        float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

        for (size_t h = 0; h < num_heads; ++h) {
            size_t offset = h * head_dim;
            for (size_t s = 0; s < num_tokens; ++s) {
                Vec dA(num_tokens, 0.0f);
                for (size_t sp = 0; sp < num_tokens; ++sp) {
                    float a = cache.attn_weights[h][s][sp];
                    for (size_t d = 0; d < head_dim; ++d) {
                        dV[sp][offset + d] += a * d_concat[s][offset + d];
                        dA[sp] += d_concat[s][offset + d] * cache.V[sp][offset + d];
                    }
                }
                float sum_adA = 0.0f;
                for (size_t sp = 0; sp < num_tokens; ++sp) sum_adA += cache.attn_weights[h][s][sp] * dA[sp];
                for (size_t sp = 0; sp < num_tokens; ++sp) {
                    float dS = cache.attn_weights[h][s][sp] * (dA[sp] - sum_adA) * scale;
                    for (size_t d = 0; d < head_dim; ++d) {
                        dQ[s][offset + d] += dS * cache.K[sp][offset + d];
                        dK[sp][offset + d] += dS * cache.Q[s][offset + d];
                    }
                }
            }
        }

        Vec grad_in(num_tokens * d_model, 0.0f);
        for (size_t s = 0; s < num_tokens; ++s) {
            Wq.last_x = cache.last_tokens[s];
            Wk.last_x = cache.last_tokens[s];
            Wv.last_x = cache.last_tokens[s];
            Vec gq = Wq.backward(dQ[s]);
            Vec gk = Wk.backward(dK[s]);
            Vec gv = Wv.backward(dV[s]);
            for (size_t d = 0; d < d_model; ++d) {
                grad_in[s * d_model + d] = d_pre_mid[s][d] + gq[d] + gk[d] + gv[d];
            }
        }
        return grad_in;
    }

    Vec backward(const Vec& grad_flat_out) {
        return backward_with_cache(grad_flat_out, last_cache);
    }

    void adam_step(float lr) {
        Wq.adam_step(lr); Wk.adam_step(lr); Wv.adam_step(lr); Wo.adam_step(lr);
        ffn1.adam_step(lr); ffn2.adam_step(lr);
    }

    void set_quantized(bool q) {
        Wq.set_quantized(q); Wk.set_quantized(q); Wv.set_quantized(q); Wo.set_quantized(q);
        ffn1.set_quantized(q); ffn2.set_quantized(q);
    }

    size_t memory_bytes() const {
        return Wq.memory_bytes() + Wk.memory_bytes() + Wv.memory_bytes() + Wo.memory_bytes() +
               ffn1.memory_bytes() + ffn2.memory_bytes();
    }
};

// Sparse Mixture-of-Experts (Top-K conditional execution)
class SparseMoELayer {
public:
    size_t in_dim{0}, hidden_dim{0}, out_dim{0};
    size_t num_experts{6}, top_k{2};
    LinearLayer router;
    std::vector<LinearLayer> exp_w1;
    std::vector<LinearLayer> exp_w2;

    std::vector<size_t> active_experts;
    Vec active_gates;
    std::vector<Vec> exp_h1_cache;
    std::vector<Vec> exp_out_cache;
    Vec router_probs;
    Vec expert_usage_ema;

    SparseMoELayer() = default;
    SparseMoELayer(size_t in_d, size_t hid_d, size_t out_d, size_t E = 6, size_t K = 2, uint32_t seed = 303) {
        init(in_d, hid_d, out_d, E, K, seed);
    }

    void init(size_t in_d, size_t hid_d, size_t out_d, size_t E = 6, size_t K = 2, uint32_t seed = 303) {
        in_dim = in_d; hidden_dim = hid_d; out_dim = out_d;
        num_experts = E; top_k = std::min(K, E);
        router.init(in_d, E, seed);
        exp_w1.resize(E); exp_w2.resize(E);
        expert_usage_ema.assign(E, 1.0f / static_cast<float>(E));
        for (size_t e = 0; e < E; ++e) {
            exp_w1[e].init(in_d, hid_d, seed + 10 + static_cast<uint32_t>(e * 2));
            exp_w2[e].init(hid_d, out_d, seed + 11 + static_cast<uint32_t>(e * 2));
        }
    }

    Vec forward(const Vec& x, bool force_dense = false, ResourceTracker* tracker = nullptr) {
        Vec logits = router.forward(x, tracker);
        router_probs = softmax_vec(logits);
        size_t eff_k = force_dense ? num_experts : top_k;

        std::vector<size_t> idx(num_experts);
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + eff_k, idx.end(),
                          [&](size_t a, size_t b) { return router_probs[a] > router_probs[b]; });

        active_experts.assign(idx.begin(), idx.begin() + eff_k);
        active_gates.resize(eff_k);
        float gate_sum = 0.0f;
        for (size_t i = 0; i < eff_k; ++i) {
            active_gates[i] = router_probs[active_experts[i]];
            gate_sum += active_gates[i];
        }
        for (float& g : active_gates) g /= std::max(1e-8f, gate_sum);

        for (size_t e = 0; e < num_experts; ++e) {
            expert_usage_ema[e] = 0.98f * expert_usage_ema[e];
        }
        for (size_t i = 0; i < eff_k; ++i) {
            expert_usage_ema[active_experts[i]] += 0.02f * (1.0f / static_cast<float>(eff_k));
        }

        exp_h1_cache.resize(eff_k);
        exp_out_cache.resize(eff_k);
        Vec out(out_dim, 0.0f);

        // Execute ONLY the selected top-k experts; account dense equivalent for all E experts!
        for (size_t i = 0; i < eff_k; ++i) {
            size_t e = active_experts[i];
            Vec h1 = exp_w1[e].forward(x, nullptr);
            for (float& v : h1) v = std::max(0.0f, v);
            exp_h1_cache[i] = h1;
            Vec eo = exp_w2[e].forward(h1, nullptr);
            exp_out_cache[i] = eo;
            for (size_t d = 0; d < out_dim; ++d) out[d] += active_gates[i] * eo[d];
        }

        if (tracker) {
            uint64_t single_exp_flops = 2ULL * (in_dim * hidden_dim + hidden_dim * out_dim);
            tracker->record_compute(eff_k * single_exp_flops, num_experts * single_exp_flops,
                                    eff_k * hidden_dim, num_experts * hidden_dim);
        }
        return out;
    }

    Vec backward(const Vec& grad_out) {
        Vec grad_in(in_dim, 0.0f);
        Vec d_router_logits(num_experts, 0.0f);
        float target_load = 1.0f / static_cast<float>(num_experts);

        for (size_t i = 0; i < active_experts.size(); ++i) {
            size_t e = active_experts[i];
            float gate = active_gates[i];
            Vec g_eo(out_dim);
            float d_gate = 0.0f;
            for (size_t d = 0; d < out_dim; ++d) {
                g_eo[d] = grad_out[d] * gate;
                d_gate += grad_out[d] * exp_out_cache[i][d];
            }
            Vec d_h1 = exp_w2[e].backward(g_eo);
            for (size_t h = 0; h < hidden_dim; ++h) {
                if (exp_h1_cache[i][h] <= 0.0f) d_h1[h] = 0.0f;
            }
            Vec dx = exp_w1[e].backward(d_h1);
            for (size_t j = 0; j < in_dim; ++j) grad_in[j] += dx[j];
            d_router_logits[e] += d_gate * router_probs[e] * (1.0f - router_probs[e]);
        }

        // Load-balancing auxiliary gradient preventing expert collapse
        for (size_t e = 0; e < num_experts; ++e) {
            d_router_logits[e] += 0.02f * (expert_usage_ema[e] - target_load);
        }
        Vec dx_r = router.backward(d_router_logits);
        for (size_t j = 0; j < in_dim; ++j) grad_in[j] += dx_r[j];
        return grad_in;
    }

    void adam_step(float lr) {
        router.adam_step(lr);
        for (size_t e = 0; e < num_experts; ++e) {
            exp_w1[e].adam_step(lr);
            exp_w2[e].adam_step(lr);
        }
    }

    void set_quantized(bool q) {
        router.set_quantized(q);
        for (size_t e = 0; e < num_experts; ++e) {
            exp_w1[e].set_quantized(q);
            exp_w2[e].set_quantized(q);
        }
    }

    size_t memory_bytes() const {
        size_t tot = router.memory_bytes();
        for (size_t e = 0; e < num_experts; ++e) {
            tot += exp_w1[e].memory_bytes() + exp_w2[e].memory_bytes();
        }
        return tot;
    }
};

} // namespace neuro
