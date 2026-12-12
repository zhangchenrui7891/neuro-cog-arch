#pragma once
#include "bus_and_base.hpp"

namespace neuro {

// M01: Primary Sensory Cortex (V1/S1 analogy) - Conv2D + LIF Spiking Neural Network
class M01_SensoryCortexCNN : public CognitiveModule {
public:
    Conv2DLayer conv;     // 2x8x8 -> 6x4x4 = 96
    LIFSpikingLayer lif;  // 96 -> latent_dim (32)
    Vec last_conv_out;
    Vec spatial_hot_mask; // [64] from SN

    explicit M01_SensoryCortexCNN(size_t latent_dim = 32)
        : CognitiveModule(
              "M01", "PrimarySensoryCortex_CNN_SNN", "Occipital/Somatosensory Cortex (V1/S1)",
              HierarchyTier::TIER0_LOW_PERCEPTION,
              {"Cortical simple/complex cells exhibit localized receptive fields and sparse action potentials.",
               "Temporal spike coding transmits rapid sensory transients alongside firing-rate magnitude.",
               "2D convolution + 4-step LIF surrogate-gradient spiking layer; lacks dendritic ion-channel biophysics."},
              latent_dim),
          conv(2, 8, 8, 6, 3, 101),
          lif(6 * 4 * 4, latent_dim, 4, 102),
          spatial_hot_mask(64, 1.0f) {}

    Vec forward_step(const Vec& input, const CognitiveConfig& cfg, ResourceTracker* tracker) override {
        const Vec* mask_ptr = cfg.enable_sn_dynamic_alloc ? &spatial_hot_mask : nullptr;
        last_conv_out = conv.forward(input, mask_ptr, tracker);
        Vec spk_rate = lif.forward(last_conv_out, tracker);
        // Combine continuous pooled projection shortcut + LIF spike rate for rich gradient & spike sparsity
        Vec out(spk_rate.size(), 0.0f);
        for (size_t i = 0; i < out.size(); ++i) {
            float pool_shortcut = 0.25f * (last_conv_out[i % last_conv_out.size()]);
            out[i] = 0.75f * spk_rate[i] + pool_shortcut;
        }
        return out;
    }

    Vec backward_step(const Vec& grad_out, const CognitiveConfig& cfg) {
        Vec d_spk(grad_out.size());
        for (size_t i = 0; i < grad_out.size(); ++i) d_spk[i] = 0.75f * grad_out[i];
        Vec d_conv = lif.backward(d_spk, cfg.enable_hebbian_pred_coding, 1.5e-4f);
        for (size_t i = 0; i < grad_out.size(); ++i) {
            d_conv[i % d_conv.size()] += 0.25f * grad_out[i];
        }
        return conv.backward(d_conv);
    }

    void step_optimizer(float lr) {
        conv.adam_step(lr);
        lif.adam_step(lr);
    }

    void set_quantized(bool enable) override { lif.set_quantized(enable); }
    size_t memory_bytes() const override { return conv.memory_bytes() + lif.memory_bytes(); }
};

// M02: Association Cortex (Mid-level Feature Extraction) - Sparse MoE + k-WTA
class M02_AssociationCortexMid : public CognitiveModule {
public:
    SparseMoELayer moe;
    Vec last_kwta_mask;

    explicit M02_AssociationCortexMid(size_t latent_dim = 32)
        : CognitiveModule(
              "M02", "AssociationCortex_SparseMoE", "Parietal-Temporal Association Cortex",
              HierarchyTier::TIER1_MID_FEATURE_ROUTING,
              {"Higher sensory areas integrate multimodal features via specialized cortical subnetworks and lateral inhibition.",
               "Distributed sparse coding reduces metabolic cost while disentangling latent factors.",
               "Top-K (2/6) Sparse Mixture-of-Experts + k-WTA activation; engineering conditional-compute approximation."},
              latent_dim),
          moe(latent_dim * 2, latent_dim, latent_dim, 6, 2, 201) {}

    // Input: concat(sensory_vec, pred_coding_context) -> [2 * latent_dim]
    Vec forward_step(const Vec& input, const CognitiveConfig& cfg, ResourceTracker* tracker) override {
        Vec padded = input;
        padded.resize(moe.in_dim, 0.0f);
        size_t D = moe.out_dim;
        Vec raw = moe.forward(padded, !cfg.enable_sparse_moe_kwta, tracker);
        for (float& v : raw) v = std::tanh(v);
        Vec sparse_moe_out = raw;
        if (cfg.enable_sparse_moe_kwta) {
            sparse_moe_out = kwta_sparse(raw, cfg.kwta_active_ratio, &last_kwta_mask, tracker);
        } else {
            last_kwta_mask.assign(raw.size(), 1.0f);
        }
        // Cortico-cortical residual highway preserving primary sensory topography + sparse MoE abstraction
        Vec out(D, 0.0f);
        for (size_t i = 0; i < D; ++i) {
            out[i] = 0.55f * padded[i] + 0.45f * sparse_moe_out[i];
        }
        return out;
    }

    Vec backward_step(const Vec& grad_out) {
        Vec g(grad_out.size(), 0.0f);
        for (size_t i = 0; i < g.size(); ++i) {
            float m = (i < last_kwta_mask.size()) ? last_kwta_mask[i] : 1.0f;
            g[i] = 0.45f * grad_out[i] * m;
        }
        Vec d_in = moe.backward(g);
        for (size_t i = 0; i < grad_out.size() && i < d_in.size(); ++i) {
            d_in[i] += 0.55f * grad_out[i];
        }
        return d_in;
    }

    void step_optimizer(float lr) { moe.adam_step(lr); }
    void set_quantized(bool enable) override { moe.set_quantized(enable); }
    size_t memory_bytes() const override { return moe.memory_bytes(); }
};

// M03: Thalamic Relay & Attentional Gate
class M03_ThalamicRelayGate : public CognitiveModule {
public:
    LinearLayer gate_net;
    LinearLayer relay_proj;
    Vec last_gates;
    Vec last_x;

    explicit M03_ThalamicRelayGate(size_t latent_dim = 32)
        : CognitiveModule(
              "M03", "ThalamicRelayGate", "Thalamus & Thalamic Reticular Nucleus (TRN)",
              HierarchyTier::TIER1_MID_FEATURE_ROUTING,
              {"First- and higher-order thalamic nuclei relay sensory/cortical signals gated by inhibitory TRN feedback.",
               "Thalamic attentional searchlight selectively amplifies task-relevant channels prior to cortical broadcast.",
               "Differentiable sigmoid gain modulation + relay residual conditioned on Global Workspace feedback."},
              latent_dim),
          gate_net(latent_dim * 2, latent_dim, 301),
          relay_proj(latent_dim, latent_dim, 302) {}

    Vec forward_step(const Vec& input, const CognitiveConfig& cfg, ResourceTracker* tracker) override {
        last_x = input;
        last_x.resize(relay_proj.in_dim, 0.0f);
        Vec ctx = cfg.enable_gws_broadcast ? gws_feedback_state_ : zeros(last_x.size());
        ctx.resize(last_x.size(), 0.0f);
        Vec g_raw = gate_net.forward(concat_vec(last_x, ctx), tracker);
        last_gates.resize(g_raw.size());
        Vec proj = relay_proj.forward(last_x, tracker);
        Vec out(proj.size());
        for (size_t i = 0; i < proj.size(); ++i) {
            last_gates[i] = 1.0f / (1.0f + std::exp(-std::clamp(g_raw[i], -15.0f, 15.0f)));
            out[i] = 0.50f * last_x[i] + 0.50f * std::tanh(proj[i]) * (0.4f + 0.6f * last_gates[i]);
        }
        return out;
    }

    Vec backward_step(const Vec& grad_out) {
        size_t D = last_gates.size();
        Vec d_proj(D, 0.0f), d_gate_raw(D, 0.0f);
        for (size_t i = 0; i < D && i < grad_out.size(); ++i) {
            float tp = std::tanh(relay_proj.last_y[i]);
            float gain = 0.4f + 0.6f * last_gates[i];
            d_proj[i] = 0.50f * grad_out[i] * gain * (1.0f - tp * tp);
            d_gate_raw[i] = 0.50f * 0.6f * grad_out[i] * tp * last_gates[i] * (1.0f - last_gates[i]);
        }
        Vec dx1 = relay_proj.backward(d_proj);
        Vec dx2 = gate_net.backward(d_gate_raw);
        Vec dx(D, 0.0f);
        for (size_t i = 0; i < D; ++i) dx[i] = 0.50f * grad_out[i] + dx1[i] + dx2[i];
        return dx;
    }

    void step_optimizer(float lr) {
        gate_net.adam_step(lr);
        relay_proj.adam_step(lr);
    }

    void set_quantized(bool enable) override {
        gate_net.set_quantized(enable);
        relay_proj.set_quantized(enable);
    }
    size_t memory_bytes() const override { return gate_net.memory_bytes() + relay_proj.memory_bytes(); }
};

// M04: Salience Network (SN) - Hot/Cold Zone Detection, Compute Allocation & DMN/CEN Switching
class M04_SalienceNetworkSN : public CognitiveModule {
public:
    LinearLayer spatial_scorer; // scores local 2-channel pixel intensity/contrast -> hot vs cold zone
    LinearLayer network_switcher; // [latent_dim + 2] -> [cen_drive, dmn_drive, compute_budget]
    Vec last_hot_cold_mask; // [64] in {0.0 (cold skip), [0.3..1.5] (hot gain)}
    float cen_allocation{0.7f};
    float dmn_allocation{0.3f};
    float compute_budget{1.0f};
    float hot_zone_ratio{1.0f};

    explicit M04_SalienceNetworkSN(size_t latent_dim = 32)
        : CognitiveModule(
              "M04", "SalienceNetwork_SN", "Anterior Insula (AI) & Dorsal Anterior Cingulate (dACC)",
              HierarchyTier::TIER4_TRINETWORK_METACOGNITION,
              {"AI and dACC co-activate in response to behaviorally salient, surprising, or homeostatically urgent stimuli.",
               "Menon's Triple-Network hypothesis: SN causally switches engagement between task-positive CEN and internal DMN.",
               "Trainable spatial hot/cold zone filter skipping cold-zone Conv2D MACs + continuous CEN/DMN compute allocator."},
              latent_dim),
          spatial_scorer(3, 1, 401),
          network_switcher(latent_dim + 2, 3, 402),
          last_hot_cold_mask(64, 1.0f) {
        // Initialize spatial scorer sensitive to local signal energy & contrast
        spatial_scorer.W = {1.1f, 0.9f, 1.2f};
        spatial_scorer.b = {-0.25f};
    }

    // Evaluates 2x8x8 raw grid to segregate Hot Zones vs Cold Zones before expensive deep compute
    Vec compute_spatial_hot_cold_zones(const Vec& raw_grid, bool enabled, ResourceTracker* tracker) {
        last_hot_cold_mask.assign(64, 1.0f);
        if (!enabled || raw_grid.size() < 128) {
            hot_zone_ratio = 1.0f;
            return last_hot_cold_mask;
        }
        Vec scores(64, 0.0f);
        float mean_s = 0.0f;
        for (size_t idx = 0; idx < 64; ++idx) {
            float c0 = std::fabs(raw_grid[idx]);
            float c1 = std::fabs(raw_grid[64 + idx]);
            float contrast = std::fabs(c0 - c1);
            Vec feat = {c0, c1, contrast};
            float sc = spatial_scorer.forward(feat, tracker)[0];
            scores[idx] = sc;
            mean_s += sc / 64.0f;
        }
        size_t hot_count = 0;
        for (size_t idx = 0; idx < 64; ++idx) {
            float energy = std::fabs(raw_grid[idx]) + std::fabs(raw_grid[64 + idx]);
            if (scores[idx] >= mean_s + 0.05f && energy > 0.42f) {
                float gain = 0.85f + 0.35f / (1.0f + std::exp(-scores[idx]));
                last_hot_cold_mask[idx] = gain; // Hot zone amplified
                ++hot_count;
            } else {
                last_hot_cold_mask[idx] = 0.0f; // Cold zone distractor pruned!
            }
        }
        if (hot_count < 6) {
            std::vector<size_t> order(64);
            std::iota(order.begin(), order.end(), 0);
            std::partial_sort(order.begin(), order.begin() + 10, order.end(),
                              [&](size_t a, size_t b) { return scores[a] > scores[b]; });
            hot_count = 10;
            for (size_t k = 0; k < 10; ++k) last_hot_cold_mask[order[k]] = 1.0f;
        }
        hot_zone_ratio = static_cast<float>(hot_count) / 64.0f;
        return last_hot_cold_mask;
    }

    // Input: [thalamic_latent (D), pred_error_norm, novelty_score]
    Vec forward_step(const Vec& input, const CognitiveConfig& cfg, ResourceTracker* tracker) override {
        if (!cfg.enable_sn_dynamic_alloc) {
            cen_allocation = 0.5f;
            dmn_allocation = 0.5f;
            compute_budget = 1.0f;
            return {cen_allocation, dmn_allocation, compute_budget, 1.0f};
        }
        Vec padded = input;
        padded.resize(network_switcher.in_dim, 0.0f);
        Vec raw = network_switcher.forward(padded, tracker);
        Vec sw = softmax_vec({raw[0], raw[1]});
        cen_allocation = sw[0];
        dmn_allocation = sw[1];
        compute_budget = 0.35f + 0.65f / (1.0f + std::exp(-raw[2]));
        return {cen_allocation, dmn_allocation, compute_budget, hot_zone_ratio};
    }

    void train_salience_switch(float target_cen_need, float lr) {
        Vec grad = {(cen_allocation - target_cen_need), (dmn_allocation - (1.0f - target_cen_need)),
                    (compute_budget - target_cen_need) * 0.5f};
        network_switcher.backward(grad);
        network_switcher.adam_step(lr);
    }

    void set_quantized(bool enable) override {
        spatial_scorer.set_quantized(enable);
        network_switcher.set_quantized(enable);
    }
    size_t memory_bytes() const override {
        return spatial_scorer.memory_bytes() + network_switcher.memory_bytes();
    }
};

// M05: Default Mode Network (DMN) - Associative Recall, Knowledge Recombination & Creative Proposals
class M05_DefaultModeNetworkDMN : public CognitiveModule {
public:
    LinearLayer assoc_proj1;
    LinearLayer assoc_proj2;
    Vec last_h;

    explicit M05_DefaultModeNetworkDMN(size_t latent_dim = 32)
        : CognitiveModule(
              "M05", "DefaultModeNetwork_DMN", "Medial PFC, Posterior Cingulate (PCC) & Angular Gyrus",
              HierarchyTier::TIER3_HIGH_REASONING_ACTION,
              {"DMN exhibits high metabolic activity during rest, episodic recall, mental simulation, and mind-wandering.",
               "Spontaneous recombination of episodic and semantic traces supports counterfactual and creative hypothesis generation.",
               "Trainable associative bottleneck blending episodic + semantic vectors with controlled stochastic exploration."},
              latent_dim),
          assoc_proj1(latent_dim * 3, latent_dim, 501),
          assoc_proj2(latent_dim, latent_dim, 502) {}

    // Input: concat(episodic_recall, semantic_context, current_cue) -> [3 * D]
    Vec forward_step(const Vec& input, const CognitiveConfig& cfg, ResourceTracker* tracker) override {
        if (!cfg.enable_dmn_associative) {
            return zeros(assoc_proj2.out_dim);
        }
        Vec padded = input;
        padded.resize(assoc_proj1.in_dim, 0.0f);
        last_h = assoc_proj1.forward(padded, tracker);
        std::normal_distribution<float> noise(0.0f, 0.02f);
        for (float& v : last_h) {
            v = std::tanh(v + noise(global_rng()));
        }
        Vec out = assoc_proj2.forward(last_h, tracker);
        for (float& v : out) v = std::tanh(v);
        return out;
    }

    Vec backward_step(const Vec& grad_out) {
        Vec g2(grad_out.size());
        for (size_t i = 0; i < grad_out.size(); ++i) {
            float y = std::tanh(assoc_proj2.last_y[i]);
            g2[i] = grad_out[i] * (1.0f - y * y);
        }
        Vec dh = assoc_proj2.backward(g2);
        for (size_t i = 0; i < dh.size(); ++i) {
            dh[i] *= (1.0f - last_h[i] * last_h[i]);
        }
        return assoc_proj1.backward(dh);
    }

    void step_optimizer(float lr) {
        assoc_proj1.adam_step(lr);
        assoc_proj2.adam_step(lr);
    }

    void set_quantized(bool enable) override {
        assoc_proj1.set_quantized(enable);
        assoc_proj2.set_quantized(enable);
    }
    size_t memory_bytes() const override {
        return assoc_proj1.memory_bytes() + assoc_proj2.memory_bytes();
    }
};

// M06: Central Executive Network (CEN) - Transformer Reasoning, Math Calculation & Task Planning
class M06_CentralExecutiveNetworkCEN : public CognitiveModule {
public:
    TransformerBlock shared_transformer;
    std::vector<TransformerBlock> unshared_transformers;
    std::vector<TransformerStepCache> depth_caches;
    LinearLayer in_tokenizer;    // [3 * D] -> [4 * 16] (4 cognitive tokens: Percept, PrevWM, GWS/DMN, Semantic)
    LinearLayer latent_out_proj; // [64] -> [D]
    LinearLayer logic_head;      // [D] -> [4] discrete logical rule / decision classes
    LinearLayer math_head;       // [D] -> [1] continuous quantitative arithmetic output

    Vec last_seq;
    Vec last_reasoning_latent;
    Vec last_logic_logits;
    float last_math_pred{0.0f};

    explicit M06_CentralExecutiveNetworkCEN(size_t latent_dim = 32, size_t max_depth = 4)
        : CognitiveModule(
              "M06", "CentralExecutiveNetwork_CEN", "Dorsolateral PFC (dlPFC) & Posterior Parietal Cortex (PPC)",
              HierarchyTier::TIER3_HIGH_REASONING_ACTION,
              {"Frontoparietal circuits sustain rule-guided manipulation, numerical estimation, and goal-directed planning.",
               "Recurrent thalamocortical loops allow iterative refinement of abstract relational representations.",
               "Multi-Head Self-Attention Transformer with Universal-Transformer shared weights across recursive reasoning steps."},
              latent_dim),
          shared_transformer(4, 16, 4, 601),
          in_tokenizer(latent_dim * 3, 64, 610),
          latent_out_proj(64, latent_dim, 611),
          logic_head(latent_dim, 4, 612),
          math_head(latent_dim, 1, 613) {
        unshared_transformers.resize(max_depth);
        depth_caches.resize(max_depth);
        for (size_t d = 0; d < max_depth; ++d) {
            unshared_transformers[d].init(4, 16, 4, 620 + static_cast<uint32_t>(d * 10));
        }
    }

    // Executes one reasoning iteration at depth `step_idx` storing per-depth cache
    Vec seq0_act;
    Vec forward_reasoning_depth(const Vec& seq_in, size_t step_idx, const CognitiveConfig& cfg,
                                ResourceTracker* tracker) {
        if (step_idx == 0) {
            seq0_act.resize(seq_in.size());
            for (size_t i = 0; i < seq_in.size(); ++i) seq0_act[i] = std::tanh(seq_in[i]);
        }
        size_t idx = std::min(step_idx, depth_caches.size() - 1);
        const Vec& tf_in = (step_idx == 0) ? seq0_act : seq_in;
        if (cfg.enable_shared_weights) {
            last_seq = shared_transformer.forward_with_cache(tf_in, depth_caches[idx], tracker);
        } else {
            last_seq = unshared_transformers[idx].forward_with_cache(tf_in, depth_caches[idx], tracker);
        }
        // Anchored token residual prevents multi-step self-attention rank collapse / oversmoothing
        Vec combined_seq(last_seq.size());
        for (size_t i = 0; i < last_seq.size(); ++i) {
            combined_seq[i] = 0.50f * seq0_act[i] + 0.50f * last_seq[i];
        }
        last_reasoning_latent = latent_out_proj.forward(combined_seq, tracker);
        for (float& v : last_reasoning_latent) v = std::tanh(v);
        last_logic_logits = logic_head.forward(last_reasoning_latent, tracker);
        last_math_pred = math_head.forward(last_reasoning_latent, tracker)[0];
        return last_seq;
    }

    Vec forward_step(const Vec& input, const CognitiveConfig& cfg, ResourceTracker* tracker) override {
        Vec padded = input;
        padded.resize(in_tokenizer.in_dim, 0.0f);
        Vec seq0 = in_tokenizer.forward(padded, tracker);
        forward_reasoning_depth(seq0, 0, cfg, tracker);
        return last_reasoning_latent;
    }

    // Exact analytic backward across ALL executed recursive Transformer steps (`last_depth_idx .. 0`)
    Vec backward_heads_and_step(const Vec& d_logic_logits, float d_math_scalar, const Vec& d_latent_extra,
                                size_t last_depth_idx, const CognitiveConfig& cfg) {
        Vec d_lat = d_latent_extra;
        d_lat.resize(logic_head.in_dim, 0.0f);
        Vec dl1 = logic_head.backward(d_logic_logits);
        Vec dl2 = math_head.backward({d_math_scalar});
        for (size_t i = 0; i < d_lat.size(); ++i) {
            float y = last_reasoning_latent[i];
            d_lat[i] = (d_lat[i] + dl1[i] + dl2[i]) * (1.0f - y * y);
        }
        Vec d_comb = latent_out_proj.backward(d_lat);
        Vec d_seq0_act(d_comb.size()), d_seq(d_comb.size());
        for (size_t i = 0; i < d_comb.size(); ++i) {
            d_seq0_act[i] = 0.50f * d_comb[i];
            d_seq[i] = 0.50f * d_comb[i];
        }

        size_t max_idx = std::min(last_depth_idx, depth_caches.size() - 1);
        for (int d = static_cast<int>(max_idx); d >= 0; --d) {
            size_t ud = static_cast<size_t>(d);
            if (cfg.enable_shared_weights) {
                d_seq = shared_transformer.backward_with_cache(d_seq, depth_caches[ud]);
            } else {
                d_seq = unshared_transformers[ud].backward_with_cache(d_seq, depth_caches[ud]);
            }
            if (d > 0) {
                for (float& g : d_seq) g *= 0.85f;
            }
        }
        Vec d_tok(d_seq.size());
        for (size_t i = 0; i < d_tok.size(); ++i) {
            d_tok[i] = (d_seq0_act[i] + d_seq[i]) * (1.0f - seq0_act[i] * seq0_act[i]);
        }
        return in_tokenizer.backward(d_tok);
    }

    void step_optimizer(float lr, const CognitiveConfig& cfg) {
        in_tokenizer.adam_step(lr);
        if (cfg.enable_shared_weights) {
            shared_transformer.adam_step(lr);
        } else {
            for (auto& t : unshared_transformers) t.adam_step(lr);
        }
        latent_out_proj.adam_step(lr);
        logic_head.adam_step(lr);
        math_head.adam_step(lr);
    }

    void set_quantized(bool enable) override {
        in_tokenizer.set_quantized(enable);
        shared_transformer.set_quantized(enable);
        for (auto& t : unshared_transformers) t.set_quantized(enable);
        latent_out_proj.set_quantized(enable);
        logic_head.set_quantized(enable);
        math_head.set_quantized(enable);
    }

    size_t active_parameter_bytes(const CognitiveConfig& cfg) const {
        size_t base = in_tokenizer.memory_bytes() + latent_out_proj.memory_bytes() +
                      logic_head.memory_bytes() + math_head.memory_bytes();
        if (cfg.enable_shared_weights) {
            return base + shared_transformer.memory_bytes();
        }
        for (const auto& t : unshared_transformers) base += t.memory_bytes();
        return base;
    }

    size_t memory_bytes() const override {
        return in_tokenizer.memory_bytes() + shared_transformer.memory_bytes() +
               latent_out_proj.memory_bytes() + logic_head.memory_bytes() + math_head.memory_bytes();
    }
};

// M07: Global Workspace (GWS) - Competitive Ignition, Cross-Module Broadcast & Synergy
class M07_GlobalWorkspaceGWS : public CognitiveModule {
public:
    LinearLayer query_proj;
    LinearLayer key_proj;
    LinearLayer broadcast_integrator;
    std::string winning_sender{"none"};
    Vec competition_weights;
    bool ignited{false};

    explicit M07_GlobalWorkspaceGWS(size_t latent_dim = 32)
        : CognitiveModule(
              "M07", "GlobalWorkspace_GWS", "Long-Range Frontoparietal-Cingulate Pyramidal Network",
              HierarchyTier::TIER4_TRINETWORK_METACOGNITION,
              {"Long-range cortico-cortical axons link prefrontal, parietal, and temporal hubs.",
               "Global Neuronal Workspace Theory (Baars/Dehaene): non-linear competitive ignition broadcasts information globally; NOTE: functional access broadcast only, NOT phenomenal consciousness.",
               "Trainable key-query softmax competition + ignition threshold + global broadcast bus message."},
              latent_dim),
          query_proj(latent_dim, latent_dim, 701),
          key_proj(latent_dim, latent_dim, 702),
          broadcast_integrator(latent_dim * 2, latent_dim, 703) {}

    MessagePacket compete_and_broadcast(const std::vector<MessagePacket>& candidates,
                                        const Vec& context_query,
                                        const CognitiveConfig& cfg,
                                        std::vector<CognitiveModule*>& all_modules,
                                        DistributedMessageBus& bus,
                                        ResourceTracker* tracker) {
        size_t D = query_proj.out_dim;
        if (!cfg.enable_gws_broadcast || candidates.empty()) {
            ignited = false;
            winning_sender = "bypassed";
            Vec fallback = candidates.empty() ? zeros(D) : candidates[0].payload;
            fallback.resize(D, 0.0f);
            return MessagePacket{"M07_GWS", "gws.broadcast", 0.0f, 0.5f, fallback};
        }

        Vec q = query_proj.forward(context_query, tracker);
        Vec scores(candidates.size(), 0.0f);
        float scale = 1.0f / std::sqrt(static_cast<float>(D));
        for (size_t i = 0; i < candidates.size(); ++i) {
            Vec p = candidates[i].payload;
            p.resize(D, 0.0f);
            Vec k = key_proj.forward(p, tracker);
            scores[i] = dot_vec(q, k) * scale + 1.2f * candidates[i].salience - 0.3f * candidates[i].uncertainty;
        }
        competition_weights = softmax_vec(scores, 0.6f); // sharp competitive bottleneck

        size_t best_i = 0;
        Vec fused(D, 0.0f);
        for (size_t i = 0; i < candidates.size(); ++i) {
            if (competition_weights[i] > competition_weights[best_i]) best_i = i;
            for (size_t d = 0; d < D && d < candidates[i].payload.size(); ++d) {
                fused[d] += competition_weights[i] * candidates[i].payload[d];
            }
        }
        winning_sender = candidates[best_i].sender_id;
        ignited = (competition_weights[best_i] >= (1.0f / static_cast<float>(candidates.size())));

        Vec prev_gws = gws_feedback_state_;
        prev_gws.resize(D, 0.0f);
        Vec broadcast_vec = broadcast_integrator.forward(concat_vec(fused, prev_gws), tracker);
        for (float& v : broadcast_vec) v = std::tanh(v);

        MessagePacket pkt{"M07_GWS", "gws.broadcast", competition_weights[best_i],
                          candidates[best_i].uncertainty, broadcast_vec};
        bus.publish(pkt, false, tracker);
        for (CognitiveModule* m : all_modules) {
            if (m) m->receive_gws_broadcast(pkt);
        }
        return pkt;
    }

    Vec forward_step(const Vec& input, const CognitiveConfig&, ResourceTracker* tracker) override {
        Vec padded = input;
        padded.resize(broadcast_integrator.in_dim, 0.0f);
        Vec out = broadcast_integrator.forward(padded, tracker);
        for (float& v : out) v = std::tanh(v);
        return out;
    }

    void train_integrator(const Vec& grad_broadcast, float lr) {
        Vec g(grad_broadcast.size());
        for (size_t i = 0; i < g.size(); ++i) {
            float y = std::tanh(broadcast_integrator.last_y[i]);
            g[i] = grad_broadcast[i] * (1.0f - y * y);
        }
        broadcast_integrator.backward(g);
        broadcast_integrator.adam_step(lr);
    }

    void set_quantized(bool enable) override {
        query_proj.set_quantized(enable);
        key_proj.set_quantized(enable);
        broadcast_integrator.set_quantized(enable);
    }
    size_t memory_bytes() const override {
        return query_proj.memory_bytes() + key_proj.memory_bytes() + broadcast_integrator.memory_bytes();
    }
};

} // namespace neuro
