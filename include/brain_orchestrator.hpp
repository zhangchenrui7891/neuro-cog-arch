#pragma once
#include "modules_memory_control.hpp"
#include "modules_perception_gws.hpp"
#include <fstream>
#include <string>

namespace neuro {

struct CognitiveCycleOutput {
    int chosen_action{0};
    int predicted_logic_class{0};
    float predicted_math_value{0.0f};
    Vec combined_action_probs;
    Vec logic_probs;
    Vec executive_latent;
    Vec thalamic_latent;
    Vec integrated_memory_cue; // Entorhinal-like blend of current Thalamic + delay Working Memory
    float uncertainty{0.5f};
    float consistency{1.0f};
    float pred_coding_error{0.0f};
    float hot_zone_ratio{1.0f};
    float cen_allocation{0.5f};
    float dmn_allocation{0.5f};
    size_t recursive_steps_used{1};
    std::string gws_winner;
};

class DistributedCognitiveArchitecture {
public:
    CognitiveConfig cfg;
    ResourceTracker tracker;
    DistributedMessageBus bus;

    // 16 Collaborating Functional Modules
    M01_SensoryCortexCNN m01_sensory;
    M02_AssociationCortexMid m02_assoc;
    M03_ThalamicRelayGate m03_thalamus;
    M04_SalienceNetworkSN m04_sn;
    M05_DefaultModeNetworkDMN m05_dmn;
    M06_CentralExecutiveNetworkCEN m06_cen;
    M07_GlobalWorkspaceGWS m07_gws;
    M08_WorkingMemoryPFC m08_wm;
    M09_HippocampalEpisodicMemory m09_hippocampus;
    M10_NeocorticalSemanticMemory m10_semantic;
    M11_ProceduralMemorySkillMoE m11_procedural;
    M12_BasalGangliaRL m12_bg_rl;
    M13_CerebellarForwardCorrection m13_cerebellum;
    M14_LatentWorldModel m14_world_model;
    M15_PredictiveCodingHierarchy m15_pred_coding;
    M16_MetacognitiveMonitorPFC m16_metacog;

    std::vector<CognitiveModule*> modules;
    uint64_t grad_accum_count_{0};

    explicit DistributedCognitiveArchitecture(const CognitiveConfig& config = CognitiveConfig{})
        : cfg(config),
          bus(2),
          m01_sensory(config.latent_dim),
          m02_assoc(config.latent_dim),
          m03_thalamus(config.latent_dim),
          m04_sn(config.latent_dim),
          m05_dmn(config.latent_dim),
          m06_cen(config.latent_dim, config.max_recursive_depth),
          m07_gws(config.latent_dim),
          m08_wm(config.latent_dim),
          m09_hippocampus(config.latent_dim),
          m10_semantic(config.latent_dim, 8),
          m11_procedural(config.latent_dim, 4),
          m12_bg_rl(config.latent_dim, 4),
          m13_cerebellum(config.latent_dim, 5),
          m14_world_model(config.latent_dim, 4),
          m15_pred_coding(config.latent_dim),
          m16_metacog(config.latent_dim) {
        modules = {
            &m01_sensory, &m02_assoc, &m03_thalamus, &m04_sn,
            &m05_dmn, &m06_cen, &m07_gws, &m08_wm,
            &m09_hippocampus, &m10_semantic, &m11_procedural, &m12_bg_rl,
            &m13_cerebellum, &m14_world_model, &m15_pred_coding, &m16_metacog
        };
        if (cfg.enable_int8_quantization) {
            set_all_quantized(true);
        }
    }

    void set_all_quantized(bool enable) {
        cfg.enable_int8_quantization = enable;
        for (CognitiveModule* m : modules) m->set_quantized(enable);
    }

    size_t total_parameter_bytes() const {
        size_t total = 0;
        for (const CognitiveModule* m : modules) {
            if (m == &m06_cen) {
                total += m06_cen.active_parameter_bytes(cfg);
            } else {
                total += m->memory_bytes();
            }
        }
        return total;
    }

    // ---------------- Checkpointing (trainable weights of all 16 modules) ----------------
    // Saves every trainable weight/bias tensor. Not saved: Adam moments, EWC anchors, and the
    // non-parametric episodic trace store of M09 (so a reloaded model is suitable for inference /
    // fine-tuning, not for bit-exact resumption of an interrupted run).
    static void add_linear(std::vector<Vec*>& ps, LinearLayer& l) { ps.push_back(&l.W); ps.push_back(&l.b); }
    static void add_tf(std::vector<Vec*>& ps, TransformerBlock& t) {
        for (LinearLayer* l : {&t.Wq, &t.Wk, &t.Wv, &t.Wo, &t.ffn1, &t.ffn2}) add_linear(ps, *l);
    }
    static void add_moe(std::vector<Vec*>& ps, SparseMoELayer& m) {
        add_linear(ps, m.router);
        for (auto& l : m.exp_w1) add_linear(ps, l);
        for (auto& l : m.exp_w2) add_linear(ps, l);
    }
    std::vector<Vec*> collect_params() {
        std::vector<Vec*> ps;
        ps.push_back(&m01_sensory.conv.kernels); ps.push_back(&m01_sensory.conv.bias);
        add_linear(ps, m01_sensory.lif.syn);
        add_moe(ps, m02_assoc.moe);
        add_linear(ps, m03_thalamus.gate_net); add_linear(ps, m03_thalamus.relay_proj);
        add_linear(ps, m04_sn.spatial_scorer); add_linear(ps, m04_sn.network_switcher);
        add_linear(ps, m05_dmn.assoc_proj1); add_linear(ps, m05_dmn.assoc_proj2);
        add_tf(ps, m06_cen.shared_transformer);
        for (auto& t : m06_cen.unshared_transformers) add_tf(ps, t);
        for (LinearLayer* l : {&m06_cen.in_tokenizer, &m06_cen.latent_out_proj, &m06_cen.logic_head, &m06_cen.math_head}) add_linear(ps, *l);
        for (LinearLayer* l : {&m07_gws.query_proj, &m07_gws.key_proj, &m07_gws.broadcast_integrator}) add_linear(ps, *l);
        for (LinearLayer* l : {&m08_wm.forget_gate, &m08_wm.input_gate, &m08_wm.candidate_net}) add_linear(ps, *l);
        add_linear(ps, m09_hippocampus.dg_separator); add_linear(ps, m09_hippocampus.ca3_fast_assoc);
        for (LinearLayer* l : {&m10_semantic.sem_fc1, &m10_semantic.sem_fc2, &m10_semantic.concept_classifier}) add_linear(ps, *l);
        add_moe(ps, m11_procedural.skill_moe);
        for (LinearLayer* l : {&m12_bg_rl.direct_go_net, &m12_bg_rl.indirect_nogo_net, &m12_bg_rl.critic_value_net}) add_linear(ps, *l);
        add_linear(ps, m13_cerebellum.granule_expansion); add_linear(ps, m13_cerebellum.purkinje_readout);
        for (LinearLayer* l : {&m14_world_model.dynamics_h, &m14_world_model.next_state_fc, &m14_world_model.reward_fc}) add_linear(ps, *l);
        add_linear(ps, m15_pred_coding.top_down_predictor); add_linear(ps, m15_pred_coding.error_encoder);
        add_linear(ps, m16_metacog.calibration_net);
        return ps;
    }
    double param_checksum() {
        double s = 0.0; size_t k = 0;
        for (Vec* v : collect_params()) for (float x : *v) s += static_cast<double>(x) * static_cast<double>((++k % 97) + 1);
        return s;
    }
    bool save_checkpoint(const std::string& path) {
        std::ofstream f(path, std::ios::binary);
        if (!f) return false;
        const char magic[8] = {'N','C','A','C','K','P','T','1'};
        f.write(magic, 8);
        auto ps = collect_params();
        uint64_t n = ps.size();
        f.write(reinterpret_cast<const char*>(&n), sizeof(n));
        for (Vec* v : ps) {
            uint64_t sz = v->size();
            f.write(reinterpret_cast<const char*>(&sz), sizeof(sz));
            f.write(reinterpret_cast<const char*>(v->data()), static_cast<std::streamsize>(sz * sizeof(float)));
        }
        return static_cast<bool>(f);
    }
    bool load_checkpoint(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        char magic[8];
        f.read(magic, 8);
        if (std::string(magic, 8) != "NCACKPT1") return false;
        auto ps = collect_params();
        uint64_t n = 0;
        f.read(reinterpret_cast<char*>(&n), sizeof(n));
        if (n != ps.size()) return false;
        for (Vec* v : ps) {
            uint64_t sz = 0;
            f.read(reinterpret_cast<char*>(&sz), sizeof(sz));
            if (sz != v->size()) return false;
            f.read(reinterpret_cast<char*>(v->data()), static_cast<std::streamsize>(sz * sizeof(float)));
        }
        if (cfg.enable_int8_quantization) set_all_quantized(true); // refresh INT8 shadows
        return static_cast<bool>(f);
    }

    void reset_short_term_state() {
        m08_wm.reset_episode();
        bus.clear_cycle();
    }

    // Full Hierarchical & Distributed Cognitive Step across all 16 modules
    CognitiveCycleOutput cognitive_step(const Vec& raw_sensory_grid, bool explore_actions = false) {
        bus.clear_cycle();
        CognitiveCycleOutput out;
        size_t D = cfg.latent_dim;

        // 1. SN Spatial Hot/Cold Zone Pre-screening -> modulates M01 Sensory Cortex compute & filters clutter
        m01_sensory.spatial_hot_mask = m04_sn.compute_spatial_hot_cold_zones(
            raw_sensory_grid, cfg.enable_sn_dynamic_alloc, &tracker);
        out.hot_zone_ratio = m04_sn.hot_zone_ratio;

        // 2. Tier 0 & Tier 1 Perception + Predictive Coding residual loop
        Vec s_feat = m01_sensory.forward_step(raw_sensory_grid, cfg, &tracker);
        Vec pc_err_ctx = m15_pred_coding.forward_step(s_feat, cfg, &tracker);
        out.pred_coding_error = m15_pred_coding.last_pred_error_norm;

        Vec mid_feat = m02_assoc.forward_step(concat_vec(s_feat, pc_err_ctx), cfg, &tracker);
        Vec thal_vec = m03_thalamus.forward_step(mid_feat, cfg, &tracker);
        out.thalamic_latent = thal_vec;

        // Working Memory delay read (returns t-1 held trace while latching t into WM state)
        Vec wm_vec = m08_wm.forward_step(thal_vec, cfg, &tracker);

        // Entorhinal-style integrated cue binding present sensory (t) + working memory context (t-1)
        out.integrated_memory_cue.resize(D);
        for (size_t i = 0; i < D; ++i) {
            // Orthogonal half-split + blend preserves distinct t and t-1 signatures for episodic/semantic lookup
            out.integrated_memory_cue[i] = (i < D / 2)
                ? (0.80f * thal_vec[i] + 0.20f * wm_vec[i])
                : (0.20f * thal_vec[i] + 0.80f * wm_vec[i]);
        }

        bus.publish({"M03_Thalamus", "sensory.thalamic", 0.75f + 0.2f * out.pred_coding_error,
                     0.35f, thal_vec}, true, &tracker);
        bus.publish({"M08_WM", "memory.working", 0.72f, 0.28f, wm_vec}, true, &tracker);

        // 3. Distributed Concurrent Execution of Hippocampal Episodic, Neocortical Semantic & SN Switcher
        auto fut_ep = bus.submit_async([&]() {
            return m09_hippocampus.forward_step(out.integrated_memory_cue, cfg, &tracker);
        });

        auto fut_sem_sn = bus.submit_async([&]() {
            Vec sem_v = m10_semantic.forward_step(out.integrated_memory_cue, cfg, &tracker);
            float novelty = 1.0f - std::fabs(cosine_sim(out.integrated_memory_cue, sem_v));
            Vec sn_in = thal_vec;
            sn_in.push_back(out.pred_coding_error);
            sn_in.push_back(novelty);
            Vec sn_alloc = m04_sn.forward_step(sn_in, cfg, &tracker);
            return std::make_pair(sem_v, sn_alloc);
        });

        Vec ep_vec = fut_ep.get();
        auto [sem_vec, sn_alloc] = fut_sem_sn.get();
        out.cen_allocation = sn_alloc[0];
        out.dmn_allocation = sn_alloc[1];

        bus.publish({"M09_Hippocampus", "memory.episodic", 0.68f, 0.30f, ep_vec}, true, &tracker);
        bus.publish({"M10_Semantic", "memory.semantic", 0.70f, 0.25f, sem_vec}, true, &tracker);

        // 4. Default Mode Network (DMN) associative synthesis
        Vec dmn_vec(D, 0.0f);
        if (cfg.enable_dmn_associative && (!cfg.enable_sn_dynamic_alloc || out.dmn_allocation > 0.22f)) {
            dmn_vec = m05_dmn.forward_step(
                concat_vec(concat_vec(ep_vec, sem_vec), out.integrated_memory_cue), cfg, &tracker);
            bus.publish({"M05_DMN", "trinet.dmn", 0.55f + 0.4f * out.dmn_allocation, 0.38f, dmn_vec},
                        true, &tracker);
        }

        // 5. Global Workspace (GWS) Competitive Ignition & Broadcast to all 16 modules
        auto candidates = bus.drain_gws_candidates();
        MessagePacket gws_pkt = m07_gws.compete_and_broadcast(
            candidates, out.integrated_memory_cue, cfg, modules, bus, &tracker);
        out.gws_winner = m07_gws.winning_sender;

        // 6. Central Executive Network (CEN) + Multi-Path World Model + Metacognitive Recursive Loop
        Vec blended_ctx(D, 0.0f);
        if (cfg.enable_gws_broadcast) {
            for (size_t i = 0; i < D; ++i) {
                blended_ctx[i] = out.cen_allocation * gws_pkt.payload[i] +
                                 out.dmn_allocation * dmn_vec[i] +
                                 0.40f * ep_vec[i] + 0.35f * sem_vec[i];
            }
        } else {
            // Without Global Workspace broadcast, CEN cannot access cross-module memory/WM broadcast synergy
            blended_ctx = zeros(D);
        }

        Vec effective_wm_for_cen = cfg.enable_wm_to_cen ? wm_vec : zeros(D);
        Vec cen_raw_in = concat_vec(concat_vec(thal_vec, effective_wm_for_cen), blended_ctx);
        Vec seq_state = m06_cen.in_tokenizer.forward(cen_raw_in, &tracker);

        size_t max_d = (cfg.enable_metacog_recursion || cfg.force_max_depth) ? cfg.max_recursive_depth : 1;
        Vec wm_rollout_q(4, 0.0f);
        Vec bg_logits(4, 0.0f);

        for (size_t d = 0; d < max_d; ++d) {
            seq_state = m06_cen.forward_reasoning_depth(seq_state, d, cfg, &tracker);
            out.executive_latent = m06_cen.last_reasoning_latent;
            out.logic_probs = softmax_vec(m06_cen.last_logic_logits);

            bg_logits = m12_bg_rl.forward_step(out.executive_latent, cfg, &tracker);
            if (d == 0) {
                float spread = 0.0f;
                wm_rollout_q = m14_world_model.evaluate_multipath_rollouts(
                    out.executive_latent, cfg, &spread, &tracker);
            }

            bool halt = m16_metacog.should_halt_recursion(
                out.logic_probs, m12_bg_rl.last_action_probs, wm_rollout_q,
                out.pred_coding_error, d, cfg, &tracker);
            out.recursive_steps_used = d + 1;
            out.uncertainty = m16_metacog.last_uncertainty;
            out.consistency = m16_metacog.last_consistency_score;

            if (!cfg.force_max_depth && halt) break;

            // Inject episodic + GWS verification context during deeper recursive deliberation
            for (size_t i = 0; i < seq_state.size(); ++i) {
                float fb = 0.6f * gws_pkt.payload[i % D] + 0.4f * ep_vec[i % D];
                seq_state[i] = 0.85f * seq_state[i] + 0.15f * fb;
            }
        }

        // 7. Procedural Habit MoE + Cerebellar Fine Forward Error Correction
        Vec proc_logits = m11_procedural.forward_step(out.executive_latent, cfg, &tracker);
        Vec cereb_corr = m13_cerebellum.forward_step(out.executive_latent, cfg, &tracker);

        out.predicted_math_value = m06_cen.last_math_pred + 0.35f * cereb_corr[0];
        out.predicted_logic_class = static_cast<int>(
            std::distance(out.logic_probs.begin(),
                          std::max_element(out.logic_probs.begin(), out.logic_probs.end())));

        Vec total_act_logits(4, 0.0f);
        for (size_t a = 0; a < 4; ++a) {
            total_act_logits[a] = 1.0f * bg_logits[a] +
                                  0.95f * m06_cen.last_logic_logits[a] +
                                  0.55f * wm_rollout_q[a] +
                                  0.35f * proc_logits[a] +
                                  0.25f * cereb_corr[1 + a];
        }
        out.combined_action_probs = softmax_vec(total_act_logits, explore_actions ? 0.80f : 0.25f);
        if (explore_actions) {
            std::discrete_distribution<int> dist(out.combined_action_probs.begin(),
                                                 out.combined_action_probs.end());
            out.chosen_action = dist(global_rng());
        } else {
            out.chosen_action = static_cast<int>(
                std::distance(out.combined_action_probs.begin(),
                              std::max_element(out.combined_action_probs.begin(),
                                               out.combined_action_probs.end())));
        }
        return out;
    }

    // Supervised + RL + Hebbian + Predictive Coding + World Model Multi-Mechanism Learning Update
    void learn_from_experience(const CognitiveCycleOutput& step_out,
                               int target_logic_class,
                               float target_math_val,
                               float env_reward,
                               const Vec& next_raw_grid,
                               bool terminal,
                               int task_id = 0) {
        float lr = cfg.base_lr;
        size_t D = cfg.latent_dim;

        // 1. FIRST run all analytic backward passes on current step's intact cached activations!
        Vec d_logic(4, 0.0f);
        bool logic_wrong = false;
        if (target_logic_class >= 0 && target_logic_class < 4) {
            d_logic = step_out.logic_probs;
            d_logic[target_logic_class] -= 1.0f;
            logic_wrong = (step_out.predicted_logic_class != target_logic_class);
        }
        float d_math = (step_out.predicted_math_value - target_math_val);

        // Cerebellar climbing-fiber residual correction update
        float cen_raw_math_err = target_math_val - m06_cen.last_math_pred;
        Vec cereb_target(5, 0.0f);
        cereb_target[0] = cen_raw_math_err;
        if (target_logic_class >= 0 && target_logic_class < 4) {
            cereb_target[1 + target_logic_class] = 0.5f;
        }
        m13_cerebellum.train_climbing_fiber_error(cereb_target, lr);

        // CEN -> WM, GWS, DMN, Thalamus, Association MoE, Sensory CNN+LIF Analytic Backpropagation
        ++grad_accum_count_;
        bool do_step = (grad_accum_count_ % 4 == 0) || terminal;

        Vec zero_extra(D, 0.0f);
        Vec d_cen_in = m06_cen.backward_heads_and_step(
            d_logic, d_math, zero_extra, step_out.recursive_steps_used - 1, cfg);
        if (do_step) m06_cen.step_optimizer(lr, cfg);

        Vec d_thal(D, 0.0f), d_wm(D, 0.0f), d_blend(D, 0.0f);
        for (size_t i = 0; i < D; ++i) {
            d_thal[i] = d_cen_in[i];
            d_wm[i] = d_cen_in[D + i];
            d_blend[i] = d_cen_in[2 * D + i];
        }

        if (cfg.enable_gws_broadcast) {
            m08_wm.backward_step(d_wm);
            if (do_step) m08_wm.step_optimizer(lr);
            m07_gws.train_integrator(d_blend, lr * 0.5f);
        }
        if (cfg.enable_dmn_associative && step_out.dmn_allocation > 0.22f) {
            Vec d_dmn(D);
            for (size_t i = 0; i < D; ++i) d_dmn[i] = d_blend[i] * step_out.dmn_allocation;
            m05_dmn.backward_step(d_dmn);
            if (do_step) m05_dmn.step_optimizer(lr * 0.7f);
        }

        Vec d_mid = m03_thalamus.backward_step(d_thal);
        if (do_step) m03_thalamus.step_optimizer(lr);

        Vec d_assoc_in = m02_assoc.backward_step(d_mid);
        if (do_step) m02_assoc.step_optimizer(lr);

        Vec d_sens(D, 0.0f);
        for (size_t i = 0; i < D && i < d_assoc_in.size(); ++i) d_sens[i] = d_assoc_in[i];
        m01_sensory.backward_step(d_sens, cfg);
        if (do_step) m01_sensory.step_optimizer(lr);

        // 2. NOW safely evaluate next_raw_grid for TD(0) Basal Ganglia RPE & World Model transition
        Vec next_s = m01_sensory.conv.forward(next_raw_grid, nullptr, nullptr);
        Vec next_spk = m01_sensory.lif.forward(next_s, nullptr);
        next_spk.resize(D, 0.0f);
        float next_v = terminal ? 0.0f : m12_bg_rl.critic_value_net.forward(next_spk, nullptr)[0];

        m12_bg_rl.update_rl(step_out.chosen_action, env_reward, next_v, terminal, 0.90f, lr);
        float rpe = m12_bg_rl.last_rpe;

        m14_world_model.train_transition(step_out.executive_latent, step_out.chosen_action,
                                         next_spk, env_reward, lr);

        if (rpe > 0.05f) {
            m11_procedural.consolidate_habit(step_out.chosen_action, rpe, lr * 0.8f);
        }

        // 3. Predictive Coding & Dopamine-Modulated Oja Hebbian Plasticity
        m15_pred_coding.update_predictive_and_hebbian(rpe, lr, cfg);

        // 4. Salience Network & Metacognitive Calibration updates
        float task_difficulty = (logic_wrong || std::fabs(d_math) > 0.30f) ? 0.85f : 0.55f;
        if (cfg.enable_sn_dynamic_alloc) {
            m04_sn.train_salience_switch(task_difficulty, lr * 0.5f);
        }
        m16_metacog.train_calibration(logic_wrong, lr);

        // 5. Hippocampal Episodic Encoding & Semantic Concept Exposure using integrated_memory_cue
        int concept_id = std::clamp(task_id * 4 + std::max(0, target_logic_class), 0, 7);
        Vec target_concept_vec(D, 0.0f);
        target_concept_vec[concept_id % D] = 1.0f;
        target_concept_vec[(concept_id * 3 + 5) % D] = 0.8f;
        target_concept_vec[(concept_id * 7 + 11) % D] = -0.7f;

        float surprise = std::fabs(rpe) + step_out.pred_coding_error + (logic_wrong ? 0.8f : 0.25f);
        m09_hippocampus.encode_episode(step_out.integrated_memory_cue, target_concept_vec,
                                       concept_id, target_math_val, surprise, task_id, cfg);

        float eff_ewc = cfg.enable_sleep_replay_ewc ? cfg.ewc_lambda : 0.0f;
        m10_semantic.train_semantic_concept(step_out.integrated_memory_cue, concept_id,
                                            &target_concept_vec, lr, eff_ewc);
    }

    // NREM Sleep Replay & Synaptic Consolidation Cycle (Hippocampus -> Neocortical Semantic Memory)
    float sleep_replay_consolidate(size_t replay_cycles = 25, size_t batch_size = 16) {
        if (!cfg.enable_sleep_replay_ewc) {
            return 0.0f;
        }
        float total_loss = 0.0f;
        size_t count = 0;
        for (size_t c = 0; c < replay_cycles; ++c) {
            auto batch = m09_hippocampus.sample_sleep_replay_batch(batch_size);
            for (const auto& ep : batch) {
                Vec noisy_cue = ep.cue_latent;
                std::normal_distribution<float> nz(0.0f, 0.03f);
                for (float& v : noisy_cue) v += nz(global_rng());

                total_loss += m10_semantic.train_semantic_concept(
                    noisy_cue, ep.label, &ep.value_latent,
                    cfg.base_lr * 0.9f, cfg.ewc_lambda, &tracker);
                ++count;
            }
        }
        return (count > 0) ? (total_loss / static_cast<float>(count)) : 0.0f;
    }
};

} // namespace neuro
