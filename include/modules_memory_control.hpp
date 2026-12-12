#pragma once
#include "bus_and_base.hpp"
#include <deque>

namespace neuro {

// M08: Prefrontal Working Memory (WM) - Gated Recurrent Active Maintenance Buffer (1-Step Delay BPTT)
class M08_WorkingMemoryPFC : public CognitiveModule {
public:
    LinearLayer forget_gate;
    LinearLayer input_gate;
    LinearLayer candidate_net;
    Vec wm_state;           // Newly updated state carried into t+1
    Vec delayed_read_state; // State from t-1 read by CEN/Hippocampus at step t

    // Cached t-1 write activations for exact 1-step delay BPTT
    Vec prev_write_cat, prev_fg, prev_ig, prev_cand, prev_base_wm;
    Vec curr_write_cat, curr_fg, curr_ig, curr_cand;
    bool has_prev_write{false};

    explicit M08_WorkingMemoryPFC(size_t latent_dim = 32)
        : CognitiveModule(
              "M08", "WorkingMemory_PFC", "Ventrolateral & Dorsolateral Prefrontal Cortex",
              HierarchyTier::TIER2_MEMORY_WORLD_DYNAMICS,
              {"Persistent delay-period firing and oscillatory bursts in PFC maintain short-term task variables.",
               "Dopamine-gated prefrontal stripes selectively update or shield active working-memory slots.",
               "Differentiable gated delay buffer with 1-step BPTT maintaining t-1 context while encoding t."},
              latent_dim),
          forget_gate(latent_dim * 2, latent_dim, 801),
          input_gate(latent_dim * 2, latent_dim, 802),
          candidate_net(latent_dim * 2, latent_dim, 803),
          wm_state(latent_dim, 0.0f),
          delayed_read_state(latent_dim, 0.0f) {}

    void reset_episode() {
        std::fill(wm_state.begin(), wm_state.end(), 0.0f);
        std::fill(delayed_read_state.begin(), delayed_read_state.end(), 0.0f);
        has_prev_write = false;
    }

    // Reads held t-1 working-memory trace for current reasoning step, then gates in step t input for t+1
    Vec forward_step(const Vec& input, const CognitiveConfig&, ResourceTracker* tracker) override {
        size_t D = wm_state.size();
        Vec x = input;
        x.resize(D, 0.0f);

        delayed_read_state = wm_state;
        prev_write_cat = curr_write_cat;
        prev_fg = curr_fg;
        prev_ig = curr_ig;
        prev_cand = curr_cand;

        curr_write_cat = concat_vec(x, delayed_read_state);
        Vec fg_raw = forget_gate.forward(curr_write_cat, tracker);
        Vec ig_raw = input_gate.forward(curr_write_cat, tracker);
        Vec cand_raw = candidate_net.forward(curr_write_cat, tracker);

        curr_fg.resize(D); curr_ig.resize(D); curr_cand.resize(D);
        for (size_t i = 0; i < D; ++i) {
            // Bias forget gate slightly low & input gate high so t-1 percept is crisply latched across 1-step delay
            curr_fg[i] = 1.0f / (1.0f + std::exp(-std::clamp(fg_raw[i] - 0.8f, -15.0f, 15.0f)));
            curr_ig[i] = 1.0f / (1.0f + std::exp(-std::clamp(ig_raw[i] + 1.0f, -15.0f, 15.0f)));
            curr_cand[i] = 0.5f * x[i] + 0.5f * std::tanh(cand_raw[i]);
            wm_state[i] = curr_fg[i] * delayed_read_state[i] + curr_ig[i] * curr_cand[i];
        }
        prev_base_wm = delayed_read_state;
        has_prev_write = !prev_write_cat.empty();
        return delayed_read_state;
    }

    Vec backward_step(const Vec& grad_delayed_wm) {
        size_t D = wm_state.size();
        if (!has_prev_write || prev_fg.size() < D) return zeros(D);
        Vec dfg(D), dig(D), dcand(D);
        for (size_t i = 0; i < D && i < grad_delayed_wm.size(); ++i) {
            float th_part = std::clamp((prev_cand[i] - 0.5f * prev_write_cat[i]) * 2.0f, -0.99f, 0.99f);
            dfg[i] = grad_delayed_wm[i] * prev_base_wm[i] * prev_fg[i] * (1.0f - prev_fg[i]);
            dig[i] = grad_delayed_wm[i] * prev_cand[i] * prev_ig[i] * (1.0f - prev_ig[i]);
            dcand[i] = grad_delayed_wm[i] * prev_ig[i] * 0.5f * (1.0f - th_part * th_part);
        }
        forget_gate.last_x = prev_write_cat;
        input_gate.last_x = prev_write_cat;
        candidate_net.last_x = prev_write_cat;
        forget_gate.backward(dfg);
        input_gate.backward(dig);
        candidate_net.backward(dcand);
        return zeros(D);
    }

    void step_optimizer(float lr) {
        forget_gate.adam_step(lr);
        input_gate.adam_step(lr);
        candidate_net.adam_step(lr);
    }

    void set_quantized(bool enable) override {
        forget_gate.set_quantized(enable);
        input_gate.set_quantized(enable);
        candidate_net.set_quantized(enable);
    }
    size_t memory_bytes() const override {
        return forget_gate.memory_bytes() + input_gate.memory_bytes() + candidate_net.memory_bytes();
    }
};

struct EpisodicTrace {
    Vec dg_sparse_key;  // Dentate Gyrus pattern-separated key
    Vec cue_latent;     // Integrated entorhinal/cortical cue
    Vec value_latent;   // Associated outcome / semantic target vector
    int task_id{0};
    int label{0};
    float math_target{0.0f};
    float priority{1.0f}; // Salience / RPE surprise priority for sleep replay
    uint64_t age{0};
};

// M09: Hippocampal Episodic Memory - DG Pattern Separation, CA3 Hopfield Recall & Sleep Replay
class M09_HippocampalEpisodicMemory : public CognitiveModule {
public:
    LinearLayer dg_separator;   // Dentate Gyrus sparse expansion (D -> 2D)
    LinearLayer ca3_fast_assoc; // CA3 Hebbian fast-weight associative projection
    std::deque<EpisodicTrace> episodic_buffer;
    size_t max_episodes{1200};

    explicit M09_HippocampalEpisodicMemory(size_t latent_dim = 32)
        : CognitiveModule(
              "M09", "HippocampalEpisodicMemory", "Hippocampus (Dentate Gyrus, CA3, CA1)",
              HierarchyTier::TIER2_MEMORY_WORLD_DYNAMICS,
              {"Hippocampus rapidly encodes episodic traces; sharp-wave ripples (SWRs) replay sequences during NREM sleep.",
               "Complementary Learning Systems (McClelland et al.): fast hippocampal episodic storage feeds slow neocortical consolidation.",
               "DG k-WTA sparse projection + Modern Continuous Hopfield softmax retrieval + task-stratified replay buffer."},
              latent_dim),
          dg_separator(latent_dim, latent_dim * 2, 901),
          ca3_fast_assoc(latent_dim * 2, latent_dim, 902) {}

    Vec compute_dg_key(const Vec& cue, ResourceTracker* tracker = nullptr) {
        Vec raw = dg_separator.forward(cue, tracker);
        for (float& v : raw) v = std::tanh(v);
        return normalize_vec(kwta_sparse(raw, 0.40f, nullptr, tracker));
    }

    void encode_episode(const Vec& cue, const Vec& target_val, int label, float math_t,
                        float surprise_priority, int task_id, const CognitiveConfig& cfg,
                        ResourceTracker* tracker = nullptr) {
        Vec dg_key = compute_dg_key(cue, tracker);
        if (cfg.enable_hebbian_pred_coding) {
            ca3_fast_assoc.forward(dg_key, tracker);
            ca3_fast_assoc.last_y = target_val;
            ca3_fast_assoc.hebbian_oja_step(0.015f, std::clamp(surprise_priority, 0.2f, 2.0f));
        }

        for (auto& ep : episodic_buffer) ep.age++;
        if (episodic_buffer.size() >= max_episodes) {
            // Task-stratified forgetting control: protect consolidated minority-task memories when replay is enabled
            std::map<int, size_t> task_counts;
            for (const auto& ep : episodic_buffer) task_counts[ep.task_id]++;
            int majority_task = task_id;
            size_t max_cnt = 0;
            for (const auto& [tid, cnt] : task_counts) {
                if (cnt > max_cnt) { max_cnt = cnt; majority_task = tid; }
            }

            size_t worst_idx = 0;
            float worst_score = 1e9f;
            for (size_t i = 0; i < episodic_buffer.size(); ++i) {
                if (cfg.enable_stratified_eviction && episodic_buffer[i].task_id != majority_task) continue;
                float retention = episodic_buffer[i].priority / (1.0f + 0.002f * static_cast<float>(episodic_buffer[i].age));
                if (retention < worst_score) {
                    worst_score = retention;
                    worst_idx = i;
                }
            }
            episodic_buffer.erase(episodic_buffer.begin() + static_cast<long>(worst_idx));
        }
        episodic_buffer.push_back(EpisodicTrace{
            dg_key, cue, target_val, task_id, label, math_t,
            std::max(0.15f, surprise_priority), 0
        });
    }

    // Modern Continuous Hopfield associative retrieval with sharp inverse temperature
    Vec forward_step(const Vec& query_cue, const CognitiveConfig&, ResourceTracker* tracker) override {
        size_t D = ca3_fast_assoc.out_dim;
        Vec dg_q = compute_dg_key(query_cue, tracker);
        Vec fast_out = ca3_fast_assoc.forward(dg_q, tracker);
        for (float& v : fast_out) v = std::tanh(v);
        if (episodic_buffer.empty()) return fast_out;

        Vec sims(episodic_buffer.size());
        for (size_t i = 0; i < episodic_buffer.size(); ++i) {
            sims[i] = dot_vec(dg_q, episodic_buffer[i].dg_sparse_key);
        }
        Vec attn = softmax_vec(sims, 0.025f);
        Vec retrieved(D, 0.0f);
        for (size_t i = 0; i < episodic_buffer.size(); ++i) {
            if (attn[i] < 1e-4f) continue;
            for (size_t d = 0; d < D && d < episodic_buffer[i].value_latent.size(); ++d) {
                retrieved[d] += attn[i] * episodic_buffer[i].value_latent[d];
            }
        }
        if (tracker) {
            uint64_t fl = 2ULL * episodic_buffer.size() * dg_q.size();
            tracker->record_compute(fl, fl, episodic_buffer.size(), max_episodes);
        }
        return add_vec(retrieved, fast_out, 0.15f);
    }

    // Sample prioritized batch of episodic traces for Sleep Replay Consolidation
    std::vector<EpisodicTrace> sample_sleep_replay_batch(size_t batch_size) {
        std::vector<EpisodicTrace> batch;
        if (episodic_buffer.empty()) return batch;
        Vec weights(episodic_buffer.size());
        for (size_t i = 0; i < episodic_buffer.size(); ++i) {
            weights[i] = episodic_buffer[i].priority + 0.1f;
        }
        std::discrete_distribution<size_t> dist(weights.begin(), weights.end());
        auto& rng = global_rng();
        size_t n = std::min(batch_size, episodic_buffer.size());
        batch.reserve(n);
        for (size_t k = 0; k < n; ++k) {
            size_t idx = dist(rng);
            episodic_buffer[idx].priority *= 1.02f; // Replay strengthens retention
            batch.push_back(episodic_buffer[idx]);
        }
        return batch;
    }

    void set_quantized(bool enable) override {
        dg_separator.set_quantized(enable);
        ca3_fast_assoc.set_quantized(enable);
    }
    size_t memory_bytes() const override {
        return dg_separator.memory_bytes() + ca3_fast_assoc.memory_bytes();
    }
};

// M10: Neocortical Semantic Memory - Consolidated Concept Network with EWC Continual Learning
class M10_NeocorticalSemanticMemory : public CognitiveModule {
public:
    LinearLayer sem_fc1;
    LinearLayer sem_fc2;
    LinearLayer concept_classifier; // predicts semantic category [8 concepts across Task A & Task B]
    Vec last_h;
    Vec last_concept_logits;

    explicit M10_NeocorticalSemanticMemory(size_t latent_dim = 32, size_t num_concepts = 8)
        : CognitiveModule(
              "M10", "NeocorticalSemanticMemory", "Anterior Temporal Lobe & Multimodal Neocortex",
              HierarchyTier::TIER2_MEMORY_WORLD_DYNAMICS,
              {"Systems consolidation gradually transfers statistical regularities from hippocampus to neocortical synapses.",
               "Synaptic tagging and structural metaplasticity protect core consolidated knowledge against catastrophic interference.",
               "2-layer MLP distilled via sleep replay + Elastic Weight Consolidation (Fisher information penalty)."},
              latent_dim),
          sem_fc1(latent_dim, latent_dim * 2, 1001),
          sem_fc2(latent_dim * 2, latent_dim, 1002),
          concept_classifier(latent_dim, num_concepts, 1003) {}

    Vec forward_step(const Vec& input, const CognitiveConfig&, ResourceTracker* tracker) override {
        Vec x = input;
        x.resize(sem_fc1.in_dim, 0.0f);
        last_h = sem_fc1.forward(x, tracker);
        for (float& v : last_h) v = std::tanh(v);
        Vec sem_emb = sem_fc2.forward(last_h, tracker);
        for (float& v : sem_emb) v = std::tanh(v);
        last_concept_logits = concept_classifier.forward(sem_emb, tracker);
        return sem_emb;
    }

    float train_semantic_concept(const Vec& cue, int target_concept, const Vec* target_emb,
                                 float lr, float ewc_lambda, ResourceTracker* tracker = nullptr) {
        Vec emb = forward_step(cue, CognitiveConfig{}, tracker);
        Vec probs = softmax_vec(last_concept_logits);
        int tc = std::clamp(target_concept, 0, static_cast<int>(probs.size()) - 1);
        float loss = -std::log(std::max(1e-7f, probs[tc]));

        Vec d_logits = probs;
        d_logits[tc] -= 1.0f;
        Vec d_emb = concept_classifier.backward(d_logits);

        if (target_emb && target_emb->size() == emb.size()) {
            for (size_t i = 0; i < emb.size(); ++i) {
                float diff = emb[i] - (*target_emb)[i];
                loss += 0.25f * diff * diff;
                d_emb[i] += 0.5f * diff;
            }
        }
        for (size_t i = 0; i < d_emb.size(); ++i) {
            d_emb[i] *= (1.0f - emb[i] * emb[i]);
        }
        Vec dh = sem_fc2.backward(d_emb);
        for (size_t i = 0; i < dh.size(); ++i) {
            dh[i] *= (1.0f - last_h[i] * last_h[i]);
        }
        sem_fc1.backward(dh);

        sem_fc1.accumulate_fisher();
        sem_fc2.accumulate_fisher();
        concept_classifier.accumulate_fisher();

        sem_fc1.adam_step(lr, ewc_lambda);
        sem_fc2.adam_step(lr, ewc_lambda);
        concept_classifier.adam_step(lr, ewc_lambda);
        return loss;
    }

    void consolidate_task_anchor() {
        sem_fc1.consolidate_ewc_anchor();
        sem_fc2.consolidate_ewc_anchor();
        concept_classifier.consolidate_ewc_anchor();
    }

    void set_quantized(bool enable) override {
        sem_fc1.set_quantized(enable);
        sem_fc2.set_quantized(enable);
        concept_classifier.set_quantized(enable);
    }
    size_t memory_bytes() const override {
        return sem_fc1.memory_bytes() + sem_fc2.memory_bytes() + concept_classifier.memory_bytes();
    }
};

// M11: Procedural Memory & Skill MoE (Dorsolateral Striatum / Premotor Habit Library)
class M11_ProceduralMemorySkillMoE : public CognitiveModule {
public:
    SparseMoELayer skill_moe; // [latent_dim] -> [4 action habit logits]
    Vec last_habit_logits;

    explicit M11_ProceduralMemorySkillMoE(size_t latent_dim = 32, size_t num_actions = 4)
        : CognitiveModule(
              "M11", "ProceduralMemory_SkillMoE", "Dorsolateral Striatum (Putamen) & Premotor Cortex",
              HierarchyTier::TIER3_HIGH_REASONING_ACTION,
              {"Repeated reinforced sensorimotor sequences shift from prefrontal goal control to fast striatal habits.",
               "Chunked motor primitives execute with low cognitive load once consolidated.",
               "Top-2 Sparse MoE habit policy distilled from high-advantage reinforced actions."},
              latent_dim),
          skill_moe(latent_dim, 24, num_actions, 6, 2, 1101) {}

    Vec forward_step(const Vec& input, const CognitiveConfig& cfg, ResourceTracker* tracker) override {
        Vec x = input;
        x.resize(skill_moe.in_dim, 0.0f);
        last_habit_logits = skill_moe.forward(x, !cfg.enable_sparse_moe_kwta, tracker);
        return last_habit_logits;
    }

    void consolidate_habit(int successful_action, float advantage_weight, float lr) {
        if (advantage_weight <= 0.0f || last_habit_logits.empty()) return;
        Vec probs = softmax_vec(last_habit_logits);
        int a = std::clamp(successful_action, 0, static_cast<int>(probs.size()) - 1);
        Vec grad(probs.size());
        float w = std::clamp(advantage_weight, 0.0f, 2.0f);
        for (size_t i = 0; i < probs.size(); ++i) {
            grad[i] = w * (probs[i] - (static_cast<int>(i) == a ? 1.0f : 0.0f));
        }
        skill_moe.backward(grad);
        skill_moe.adam_step(lr);
    }

    void set_quantized(bool enable) override { skill_moe.set_quantized(enable); }
    size_t memory_bytes() const override { return skill_moe.memory_bytes(); }
};

// M12: Basal Ganglia RL - Direct/Indirect Go/No-Go Pathways & Dopamine Reward Prediction Error (RPE)
class M12_BasalGangliaRL : public CognitiveModule {
public:
    LinearLayer direct_go_net;     // Striatal D1 Go pathway
    LinearLayer indirect_nogo_net; // Striatal D2 No-Go pathway
    LinearLayer critic_value_net;  // Ventral Striatum / VTA state value V(s)
    Vec last_action_probs;
    float last_value{0.0f};
    float last_rpe{0.0f};

    explicit M12_BasalGangliaRL(size_t latent_dim = 32, size_t num_actions = 4)
        : CognitiveModule(
              "M12", "BasalGanglia_ActorCritic_RL", "Striatum (D1/D2), GPi/SNr & VTA/SNc Dopamine System",
              HierarchyTier::TIER3_HIGH_REASONING_ACTION,
              {"Phasic midbrain dopamine firing encodes temporal-difference Reward Prediction Error (Schultz et al., 1997).",
               "Opponent D1 (Go) and D2 (No-Go) striatal pathways gate thalamocortical action initiation.",
               "Actor-Critic policy gradient with explicit Go minus No-Go logits and TD(0) RPE neuromodulator."},
              latent_dim),
          direct_go_net(latent_dim, num_actions, 1201),
          indirect_nogo_net(latent_dim, num_actions, 1202),
          critic_value_net(latent_dim, 1, 1203) {}

    // Input: integrated executive state [D]; combines Go - NoGo logits
    Vec forward_step(const Vec& state, const CognitiveConfig&, ResourceTracker* tracker) override {
        Vec s = state;
        s.resize(direct_go_net.in_dim, 0.0f);
        Vec go = direct_go_net.forward(s, tracker);
        Vec nogo = indirect_nogo_net.forward(s, tracker);
        last_value = critic_value_net.forward(s, tracker)[0];
        Vec net_drive(go.size());
        for (size_t i = 0; i < go.size(); ++i) {
            net_drive[i] = go[i] - 0.7f * nogo[i];
        }
        last_action_probs = softmax_vec(net_drive);
        return net_drive;
    }

    // TD(0) update returning gradient w.r.t. input state and setting `last_rpe`
    Vec update_rl(int chosen_action, float reward, float next_state_value, bool terminal,
                  float gamma, float lr) {
        float target_v = reward + (terminal ? 0.0f : gamma * next_state_value);
        last_rpe = std::clamp(target_v - last_value, -5.0f, 5.0f);

        // Critic gradient: d(0.5*(V - target)^2)/dV = (V - target) = -RPE
        Vec d_state_v = critic_value_net.backward({-last_rpe});

        // Actor policy gradient with entropy regularization; D1 potentiated by +RPE, D2 by -RPE
        size_t A = last_action_probs.size();
        int act = std::clamp(chosen_action, 0, static_cast<int>(A) - 1);
        Vec d_go(A, 0.0f), d_nogo(A, 0.0f);
        for (size_t a = 0; a < A; ++a) {
            float ind = (static_cast<int>(a) == act) ? 1.0f : 0.0f;
            float pg = -last_rpe * (ind - last_action_probs[a]);
            float ent_grad = 0.01f * last_action_probs[a] * (std::log(std::max(1e-7f, last_action_probs[a])) + 1.0f);
            d_go[a] = pg + ent_grad;
            d_nogo[a] = -0.7f * pg;
        }
        Vec d_state_go = direct_go_net.backward(d_go);
        Vec d_state_nogo = indirect_nogo_net.backward(d_nogo);

        direct_go_net.adam_step(lr);
        indirect_nogo_net.adam_step(lr);
        critic_value_net.adam_step(lr);

        Vec d_state(d_state_v.size(), 0.0f);
        for (size_t i = 0; i < d_state.size(); ++i) {
            d_state[i] = 0.3f * (d_state_v[i] + d_state_go[i] + d_state_nogo[i]);
        }
        return d_state;
    }

    void set_quantized(bool enable) override {
        direct_go_net.set_quantized(enable);
        indirect_nogo_net.set_quantized(enable);
        critic_value_net.set_quantized(enable);
    }
    size_t memory_bytes() const override {
        return direct_go_net.memory_bytes() + indirect_nogo_net.memory_bytes() + critic_value_net.memory_bytes();
    }
};

// M13: Cerebellar Forward Error Correction (Purkinje / Climbing-Fiber Fast Supervised Residual)
class M13_CerebellarForwardCorrection : public CognitiveModule {
public:
    LinearLayer granule_expansion; // mossy fiber -> granule sparse expansion (D -> 2D)
    LinearLayer purkinje_readout;  // parallel fiber -> Purkinje continuous correction [1 + num_actions]
    Vec last_granule;
    Vec last_correction;

    explicit M13_CerebellarForwardCorrection(size_t latent_dim = 32, size_t out_dim = 5)
        : CognitiveModule(
              "M13", "CerebellarForwardCorrection", "Cerebellar Cortex (Granule-Purkinje-Inferior Olive Loop)",
              HierarchyTier::TIER3_HIGH_REASONING_ACTION,
              {"Inferior olive climbing fibers deliver supervised motor/sensory error signals to Purkinje synapses.",
               "Cerebellar internal forward models provide rapid predictive error cancellation for smooth precision.",
               "Sparse expansion + fast supervised residual head correcting CEN math & action predictions."},
              latent_dim),
          granule_expansion(latent_dim, latent_dim * 2, 1301),
          purkinje_readout(latent_dim * 2, out_dim, 1302) {}

    Vec forward_step(const Vec& input, const CognitiveConfig& cfg, ResourceTracker* tracker) override {
        Vec x = input;
        x.resize(granule_expansion.in_dim, 0.0f);
        Vec g = granule_expansion.forward(x, tracker);
        for (float& v : g) v = std::max(0.0f, v);
        last_granule = cfg.enable_sparse_moe_kwta ? kwta_sparse(g, 0.35f, nullptr, tracker) : g;
        last_correction = purkinje_readout.forward(last_granule, tracker);
        return last_correction;
    }

    void train_climbing_fiber_error(const Vec& residual_target_error, float lr) {
        // Minimize ||last_correction - residual_target_error||^2
        Vec grad(last_correction.size(), 0.0f);
        for (size_t i = 0; i < grad.size() && i < residual_target_error.size(); ++i) {
            grad[i] = last_correction[i] - residual_target_error[i];
        }
        Vec dg = purkinje_readout.backward(grad);
        for (size_t i = 0; i < dg.size(); ++i) {
            if (last_granule[i] <= 0.0f) dg[i] = 0.0f;
        }
        granule_expansion.backward(dg);
        purkinje_readout.adam_step(lr * 1.5f);
        granule_expansion.adam_step(lr);
    }

    void set_quantized(bool enable) override {
        granule_expansion.set_quantized(enable);
        purkinje_readout.set_quantized(enable);
    }
    size_t memory_bytes() const override {
        return granule_expansion.memory_bytes() + purkinje_readout.memory_bytes();
    }
};

// M14: Latent World Model - State Transition & Reward Dynamics + Multi-Path Counterfactual Rollouts
class M14_LatentWorldModel : public CognitiveModule {
public:
    size_t num_actions{4};
    LinearLayer dynamics_h;    // [D + num_actions] -> [D * 2]
    LinearLayer next_state_fc; // [D * 2] -> [D]
    LinearLayer reward_fc;     // [D * 2] -> [1]
    Vec last_h;
    Vec last_pred_next;
    float last_pred_reward{0.0f};

    explicit M14_LatentWorldModel(size_t latent_dim = 32, size_t actions = 4)
        : CognitiveModule(
              "M14", "LatentWorldModel", "Hippocampal-Prefrontal-Orbitofrontal Model-Based Loop",
              HierarchyTier::TIER2_MEMORY_WORLD_DYNAMICS,
              {"Rodent hippocampal preplay and human OFC-PFC circuits simulate future state-outcome contingencies.",
               "Internal generative world models support model-based lookahead planning without physical trial-and-error.",
               "Action-conditioned latent transition & expected reward predictor supporting multi-path rollouts."},
              latent_dim),
          num_actions(actions),
          dynamics_h(latent_dim + actions, latent_dim * 2, 1401),
          next_state_fc(latent_dim * 2, latent_dim, 1402),
          reward_fc(latent_dim * 2, 1, 1403) {}

    std::pair<Vec, float> predict_transition(const Vec& z_t, int action, ResourceTracker* tracker = nullptr) {
        size_t D = next_state_fc.out_dim;
        Vec z = z_t;
        z.resize(D, 0.0f);
        Vec one_hot(num_actions, 0.0f);
        one_hot[std::clamp(action, 0, static_cast<int>(num_actions) - 1)] = 1.0f;
        last_h = dynamics_h.forward(concat_vec(z, one_hot), tracker);
        for (float& v : last_h) v = std::tanh(v);
        Vec dz = next_state_fc.forward(last_h, tracker);
        last_pred_next.resize(D);
        for (size_t i = 0; i < D; ++i) last_pred_next[i] = std::tanh(z[i] + 0.5f * dz[i]);
        last_pred_reward = reward_fc.forward(last_h, tracker)[0];
        return {last_pred_next, last_pred_reward};
    }

    // Evaluate all candidate action paths (2-step lookahead rollout) returning expected Q-values & variance
    Vec evaluate_multipath_rollouts(const Vec& z_t, const CognitiveConfig& cfg,
                                    float* path_spread_out, ResourceTracker* tracker) {
        if (!cfg.enable_dmn_associative && !cfg.enable_metacog_recursion) {
            if (path_spread_out) *path_spread_out = 0.0f;
            return zeros(num_actions);
        }
        Vec q_imagined(num_actions, 0.0f);
        for (size_t a1 = 0; a1 < num_actions; ++a1) {
            auto [z1, r1] = predict_transition(z_t, static_cast<int>(a1), tracker);
            float best_r2 = -1e9f;
            for (size_t a2 = 0; a2 < num_actions; ++a2) {
                auto [z2, r2] = predict_transition(z1, static_cast<int>(a2), tracker);
                (void)z2;
                best_r2 = std::max(best_r2, r2);
            }
            q_imagined[a1] = r1 + 0.85f * best_r2;
        }
        if (path_spread_out) {
            float mean_q = 0.0f;
            for (float q : q_imagined) mean_q += q / static_cast<float>(num_actions);
            float var = 0.0f;
            for (float q : q_imagined) var += (q - mean_q) * (q - mean_q);
            *path_spread_out = std::sqrt(var / static_cast<float>(num_actions));
        }
        return q_imagined;
    }

    float train_transition(const Vec& z_t, int action, const Vec& z_next_true, float reward_true,
                           float lr, ResourceTracker* tracker = nullptr) {
        auto [z_pred, r_pred] = predict_transition(z_t, action, tracker);
        size_t D = z_pred.size();
        Vec d_dz(D, 0.0f);
        float loss = (r_pred - reward_true) * (r_pred - reward_true);
        for (size_t i = 0; i < D && i < z_next_true.size(); ++i) {
            float diff = z_pred[i] - z_next_true[i];
            loss += diff * diff / static_cast<float>(D);
            d_dz[i] = (2.0f * diff / static_cast<float>(D)) * (1.0f - z_pred[i] * z_pred[i]) * 0.5f;
        }
        Vec dh1 = next_state_fc.backward(d_dz);
        Vec dh2 = reward_fc.backward({2.0f * (r_pred - reward_true)});
        Vec dh(last_h.size());
        for (size_t i = 0; i < dh.size(); ++i) {
            dh[i] = (dh1[i] + dh2[i]) * (1.0f - last_h[i] * last_h[i]);
        }
        dynamics_h.backward(dh);
        dynamics_h.adam_step(lr);
        next_state_fc.adam_step(lr);
        reward_fc.adam_step(lr);
        return loss;
    }

    Vec forward_step(const Vec& input, const CognitiveConfig&, ResourceTracker* tracker) override {
        return predict_transition(input, 0, tracker).first;
    }

    void set_quantized(bool enable) override {
        dynamics_h.set_quantized(enable);
        next_state_fc.set_quantized(enable);
        reward_fc.set_quantized(enable);
    }
    size_t memory_bytes() const override {
        return dynamics_h.memory_bytes() + next_state_fc.memory_bytes() + reward_fc.memory_bytes();
    }
};

// M15: Hierarchical Predictive Coding & Three-Factor Hebbian Plasticity Module
class M15_PredictiveCodingHierarchy : public CognitiveModule {
public:
    LinearLayer top_down_predictor; // predicts bottom-up sensory feature from GWS/association state
    LinearLayer error_encoder;      // maps residual prediction error e = x - x_hat into corrective context
    Vec last_prediction;
    Vec last_error_vec;
    float last_pred_error_norm{0.0f};

    explicit M15_PredictiveCodingHierarchy(size_t latent_dim = 32)
        : CognitiveModule(
              "M15", "PredictiveCoding_HebbianPlasticity", "Deep-to-Superficial Cortical Laminar Feedback (L5/6 -> L2/3)",
              HierarchyTier::TIER1_MID_FEATURE_ROUTING,
              {"Cortical feedback projections outnumber feedforward fibers; local synapses exhibit Hebbian/STDP plasticity.",
               "Predictive Coding (Rao & Ballard; Friston): deep layers emit top-down predictions while superficial layers transmit residual prediction error.",
               "Top-down linear generative predictor + residual error feedback + dopamine-modulated Oja Hebbian update."},
              latent_dim),
          top_down_predictor(latent_dim, latent_dim, 1501),
          error_encoder(latent_dim, latent_dim, 1502),
          last_prediction(latent_dim, 0.0f),
          last_error_vec(latent_dim, 0.0f) {}

    // Input: bottom_up_sensory [D]; uses `gws_feedback_state_` as top-down generative source
    Vec forward_step(const Vec& bottom_up_sensory, const CognitiveConfig& cfg,
                     ResourceTracker* tracker) override {
        size_t D = top_down_predictor.out_dim;
        if (!cfg.enable_hebbian_pred_coding) {
            last_pred_error_norm = 0.0f;
            return zeros(D);
        }
        Vec bu = bottom_up_sensory;
        bu.resize(D, 0.0f);
        Vec td_src = gws_feedback_state_;
        td_src.resize(D, 0.0f);

        last_prediction = top_down_predictor.forward(td_src, tracker);
        for (float& v : last_prediction) v = std::tanh(v);

        last_error_vec.resize(D);
        float err_sq = 0.0f;
        for (size_t i = 0; i < D; ++i) {
            last_error_vec[i] = bu[i] - last_prediction[i];
            err_sq += last_error_vec[i] * last_error_vec[i];
        }
        last_pred_error_norm = std::sqrt(err_sq / static_cast<float>(D));
        Vec encoded_err = error_encoder.forward(last_error_vec, tracker);
        for (float& v : encoded_err) v = std::tanh(v);
        return encoded_err;
    }

    void update_predictive_and_hebbian(float neuromodulator_rpe, float lr, const CognitiveConfig& cfg) {
        if (!cfg.enable_hebbian_pred_coding) return;
        size_t D = last_error_vec.size();
        // Minimize 0.5 * ||bu - tanh(top_down)||^2
        Vec grad_td(D);
        for (size_t i = 0; i < D; ++i) {
            grad_td[i] = -last_error_vec[i] * (1.0f - last_prediction[i] * last_prediction[i]);
        }
        top_down_predictor.backward(grad_td);
        top_down_predictor.adam_step(lr);

        // Modulated Oja's Hebbian rule on error_encoder driven by tonic + phasic RPE signal
        float mod = 0.3f + 0.7f * std::tanh(std::fabs(neuromodulator_rpe));
        error_encoder.hebbian_oja_step(0.004f, mod);
    }

    void set_quantized(bool enable) override {
        top_down_predictor.set_quantized(enable);
        error_encoder.set_quantized(enable);
    }
    size_t memory_bytes() const override {
        return top_down_predictor.memory_bytes() + error_encoder.memory_bytes();
    }
};

// M16: Metacognitive Monitor (aPFC / dACC) - Uncertainty, Self-Verification & Dynamic Depth Control
class M16_MetacognitiveMonitorPFC : public CognitiveModule {
public:
    LinearLayer calibration_net; // [5 diagnostic features] -> [calibrated_uncertainty, verify_gate]
    float last_uncertainty{0.5f};
    float last_consistency_score{1.0f};
    size_t last_executed_depth{1};

    explicit M16_MetacognitiveMonitorPFC(size_t latent_dim = 32)
        : CognitiveModule(
              "M16", "MetacognitiveMonitor_aPFC", "Frontopolar Cortex (BA10 / aPFC) & Dorsal ACC",
              HierarchyTier::TIER4_TRINETWORK_METACOGNITION,
              {"Frontopolar cortex and dACC track decision confidence, conflict monitoring, and post-decision error signals.",
               "Adaptive Computation Time hypothesis: higher epistemic conflict recruits iterative frontoparietal deliberation.",
               "Calibrated entropy + cross-pathway consistency verifier controlling recursive CEN depth; NOT self-awareness."},
              latent_dim),
          calibration_net(5, 2, 1601) {}

    // Evaluates uncertainty & consistency across CEN logic probs, BG RL probs, World Model Qs, and PredError
    bool should_halt_recursion(const Vec& cen_logic_probs, const Vec& bg_rl_probs,
                               const Vec& wm_rollout_q, float pred_err_norm,
                               size_t current_depth, const CognitiveConfig& cfg,
                               ResourceTracker* tracker) {
        last_executed_depth = current_depth + 1;
        float max_ent = std::log(static_cast<float>( std::max<size_t>(2, cen_logic_probs.size()) ));
        float cen_ent = shannon_entropy(cen_logic_probs) / max_ent;
        float rl_ent = shannon_entropy(bg_rl_probs) / max_ent;

        // Self-verification: cosine agreement between CEN distribution, RL policy, and World-Model softmax
        Vec wm_probs = softmax_vec(wm_rollout_q);
        float agree_cen_rl = cosine_sim(cen_logic_probs, bg_rl_probs);
        float agree_rl_wm = cosine_sim(bg_rl_probs, wm_probs);
        last_consistency_score = 0.5f * (agree_cen_rl + agree_rl_wm);

        Vec diag = {cen_ent, rl_ent, 1.0f - last_consistency_score,
                    std::min(2.0f, pred_err_norm), static_cast<float>(current_depth) * 0.25f};
        Vec cal = calibration_net.forward(diag, tracker);
        float learned_unc = 1.0f / (1.0f + std::exp(-cal[0]));
        last_uncertainty = std::clamp(0.45f * cen_ent + 0.30f * (1.0f - last_consistency_score) + 0.25f * learned_unc,
                                      0.0f, 1.0f);

        if (!cfg.enable_metacog_recursion) return true; // Immediate halt at depth 1 when ablated
        if (current_depth + 1 >= cfg.max_recursive_depth) return true;
        return (last_uncertainty <= cfg.uncertainty_halt_threshold && last_consistency_score >= 0.62f);
    }

    void train_calibration(bool decision_was_error, float lr) {
        float target_unc = decision_was_error ? 1.0f : 0.0f;
        float pred_sig = 1.0f / (1.0f + std::exp(-calibration_net.last_y[0]));
        Vec grad = {pred_sig - target_unc, 0.0f};
        calibration_net.backward(grad);
        calibration_net.adam_step(lr);
    }

    Vec forward_step(const Vec& input, const CognitiveConfig&, ResourceTracker* tracker) override {
        Vec d = input;
        d.resize(5, 0.0f);
        return calibration_net.forward(d, tracker);
    }

    void set_quantized(bool enable) override { calibration_net.set_quantized(enable); }
    size_t memory_bytes() const override { return calibration_net.memory_bytes(); }
};

} // namespace neuro
