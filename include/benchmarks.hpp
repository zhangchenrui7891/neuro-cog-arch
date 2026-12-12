#pragma once
#include "brain_orchestrator.hpp"
#include <chrono>
#include <fstream>
#include <sstream>

namespace neuro {

struct EnvSample {
    Vec grid_2x8x8; // 128 floats: 2 channels x 8x8 spatial field with Hot Zones & Cold Zones
    int motif_id{0};
    float intensity{1.0f};
    int target_logic_class{0};
    float target_math_value{0.0f};
    int task_id{0};
};

// Procedural 2D Spatial-Temporal Reasoning, Math & Continual RL Environment (Zero hardcoded rules in model)
class MultiModalCognitiveEnv {
public:
    std::mt19937 rng;
    // Optional explicit task-context cue (task-incremental setting). Without it, Task A and Task B map
    // identical inputs to conflicting labels, so behavioural Task-A accuracy after Task B is bounded at chance.
    inline static bool task_cue = false;
    int prev_motif{0};
    float prev_intensity{0.8f};

    explicit MultiModalCognitiveEnv(uint32_t seed = 2026) : rng(seed) {}

    void reset_sequence() {
        prev_motif = 0;
        prev_intensity = 0.8f;
    }

    EnvSample next_sample(int task_id) {
        std::uniform_int_distribution<int> motif_dist(0, 3);
        std::uniform_real_distribution<float> amp_dist(0.75f, 1.35f);
        std::normal_distribution<float> cold_noise(0.0f, 0.08f);
        std::uniform_int_distribution<size_t> px_dist(0, 63);

        int motif = motif_dist(rng);
        float amp = amp_dist(rng);

        // Initialize 2x8x8 field with Cold-Zone background noise + localized low-contrast clutter distractors
        Vec grid(128, 0.0f);
        for (float& v : grid) v = cold_noise(rng);
        for (int cl = 0; cl < 5; ++cl) {
            size_t idx = px_dist(rng);
            grid[idx] += 0.16f;
            grid[64 + idx] += 0.15f; // low-contrast symmetric clutter in cold zones
        }

        // Place structured high-contrast geometric motif in a localized 3x3 Hot Zone
        size_t r0 = (motif / 2) * 4 + 1;
        size_t c0 = (motif % 2) * 4 + 1;

        auto set_px = [&](size_t ch, size_t r, size_t c, float val) {
            if (r < 8 && c < 8) grid[ch * 64 + r * 8 + c] += val;
        };

        if (motif == 0) { // Horizontal bar in Ch0 + center pulse in Ch1
            for (size_t dc = 0; dc < 3; ++dc) set_px(0, r0 + 1, c0 + dc, amp);
            set_px(1, r0 + 1, c0 + 1, amp * 0.4f);
        } else if (motif == 1) { // Vertical bar in Ch0 + dual pulse in Ch1
            for (size_t dr = 0; dr < 3; ++dr) set_px(0, r0 + dr, c0 + 1, amp);
            set_px(1, r0, c0 + 1, amp * 0.45f);
            set_px(1, r0 + 2, c0 + 1, amp * 0.45f);
        } else if (motif == 2) { // Main diagonal in Ch1 + corner anchor in Ch0
            for (size_t d = 0; d < 3; ++d) set_px(1, r0 + d, c0 + d, amp);
            set_px(0, r0, c0, amp * 0.4f);
        } else { // Cross motif opposing contrast across Ch0 & Ch1
            for (size_t d = 0; d < 3; ++d) {
                set_px(0, r0 + 1, c0 + d, amp * 0.95f);
                set_px(1, r0 + d, c0 + 1, -amp * 0.75f);
            }
        }

        if (task_cue) {
            // Row 0 is never touched by motifs (r0 in {1,5}); mark the task in a fixed corner of Ch0.
            grid[task_id == 0 ? 0 : 7] += 1.0f;
        }

        int logic_cls = 0;
        float math_val = 0.0f;
        if (task_id == 0) {
            logic_cls = (motif ^ (prev_motif % 2)) % 4;
            math_val = 0.75f * amp - 0.35f * prev_intensity + 0.15f * static_cast<float>(motif - 1.5f);
        } else {
            logic_cls = ((motif + 1) ^ ((prev_motif / 2) * 2)) % 4;
            math_val = 0.60f * amp + 0.30f * prev_intensity - 0.20f * static_cast<float>(motif);
        }

        prev_motif = motif;
        prev_intensity = amp;

        return EnvSample{grid, motif, amp, logic_cls, math_val, task_id};
    }

    static float compute_reward(int chosen_action, int target_logic_cls,
                                float pred_math, float target_math) {
        float base_r = (chosen_action == target_logic_cls) ? 1.0f : -0.35f;
        float math_bonus = std::max(-0.4f, 0.30f - 0.5f * std::fabs(pred_math - target_math));
        return base_r + math_bonus;
    }
};

struct BenchmarkMetrics {
    std::string config_name;
    uint32_t seed{0};
    double reasoning_accuracy{0.0};      // % on held-out Task B logical classification (most recent task)
    double reasoning_accuracy_task_a{0.0}; // % on held-out Task A logical classification (retention, behavioural)
    double math_rmse{0.0};               // RMSE on quantitative math calculation
    double rl_avg_reward{0.0};           // Mean episode step reward
    double learning_auc{0.0};            // Area-Under-Curve across training epochs (learning efficiency)
    double episodic_recall_acc{0.0};     // % noisy associative recall from M09 Hippocampus
    double task_a_before_acc{0.0};       // % Semantic concept accuracy on Task A right after Task A
    double task_a_after_acc{0.0};        // % Semantic concept accuracy on Task A AFTER Task B (retention)
    double task_b_after_acc{0.0};        // % Semantic concept accuracy on Task B
    double forgetting_rate{0.0};         // max(0, task_a_before - task_a_after)
    double avg_recursive_depth{1.0};     // Mean metacognitive deliberation steps
    double uncertainty_err_gap{0.0};     // Mean uncertainty(wrong) - Mean uncertainty(correct)
    double active_kflops_per_step{0.0};  // Active kFLOPs per inference step
    double compute_savings_pct{0.0};     // % FLOP savings vs dense equivalent
    double activation_sparsity_pct{0.0}; // % zero/inactive units
    double param_memory_kb{0.0};         // Active parameter footprint in KB
    double avg_latency_us{0.0};          // Wall-clock microseconds per cognitive step
};

inline double evaluate_semantic_task(DistributedCognitiveArchitecture& brain,
                                     const std::vector<std::pair<Vec, int>>& probe_set) {
    if (probe_set.empty()) return 0.0;
    size_t correct = 0;
    for (const auto& [mem_cue, concept_id] : probe_set) {
        brain.m10_semantic.forward_step(mem_cue, brain.cfg, nullptr);
        const Vec& logits = brain.m10_semantic.last_concept_logits;
        int pred = static_cast<int>(
            std::distance(logits.begin(), std::max_element(logits.begin(), logits.end())));
        if (pred == concept_id) ++correct;
    }
    return 100.0 * static_cast<double>(correct) / static_cast<double>(probe_set.size());
}

inline double evaluate_episodic_noisy_recall(DistributedCognitiveArchitecture& brain,
                                             const std::vector<std::pair<Vec, int>>& probe_set) {
    if (probe_set.empty()) return 0.0;
    std::mt19937 rng(777);
    std::normal_distribution<float> noise(0.0f, 0.14f); // Corrupted partial retrieval cue
    size_t correct = 0;
    size_t D = brain.cfg.latent_dim;

    for (const auto& [clean_cue, concept_id] : probe_set) {
        Vec corrupted = clean_cue;
        for (float& v : corrupted) v += noise(rng);
        Vec recalled = brain.m09_hippocampus.forward_step(corrupted, brain.cfg, nullptr);

        int best_c = 0;
        float best_sim = -1e9f;
        for (int c = 0; c < 8; ++c) {
            Vec proto(D, 0.0f);
            proto[c % D] = 1.0f;
            proto[(c * 3 + 5) % D] = 0.8f;
            proto[(c * 7 + 11) % D] = -0.7f;
            float sim = cosine_sim(recalled, proto);
            if (sim > best_sim) {
                best_sim = sim;
                best_c = c;
            }
        }
        if (best_c == concept_id) ++correct;
    }
    return 100.0 * static_cast<double>(correct) / static_cast<double>(probe_set.size());
}

inline BenchmarkMetrics run_experiment(const std::string& name,
                                       const CognitiveConfig& cfg,
                                       bool quantize_post_training = false,
                                       size_t epochs_per_task = 16,
                                       size_t steps_per_epoch = 85,
                                       uint32_t seed = 0,
                                       const std::string& checkpoint_path = "",
                                       std::ostream* log = nullptr) {
    // seed = 0 reproduces the original single-seed run exactly.
    init_seed_salt() = seed;
    global_rng().seed(2026 + 1000u * seed);
    CognitiveConfig train_cfg = cfg;
    train_cfg.enable_int8_quantization = false;
    DistributedCognitiveArchitecture brain(train_cfg);
    init_seed_salt() = 0;

    MultiModalCognitiveEnv env_a(1001 + 17u * seed);
    MultiModalCognitiveEnv env_b(2002 + 17u * seed);

    std::vector<double> epoch_acc_curve;
    std::vector<std::pair<Vec, int>> task_a_probes;
    std::vector<std::pair<Vec, int>> task_b_probes;

    const float orig_lr = brain.cfg.base_lr;
    auto set_cosine_lr = [&](size_t ep) {
        double frac = (epochs_per_task > 1) ? static_cast<double>(ep) / static_cast<double>(epochs_per_task - 1) : 1.0;
        double mult = 0.15 + 0.85 * 0.5 * (1.0 + std::cos(3.14159265358979323846 * frac));
        brain.cfg.base_lr = static_cast<float>(orig_lr * mult);
    };

    // ---------------- PHASE 1: Train on Task A ----------------
    for (size_t ep = 0; ep < epochs_per_task; ++ep) {
        set_cosine_lr(ep);
        env_a.reset_sequence();
        brain.reset_short_term_state();
        EnvSample cur = env_a.next_sample(0);
        size_t ep_correct = 0;

        for (size_t s = 0; s < steps_per_epoch; ++s) {
            bool explore = (ep + 2 < epochs_per_task);
            auto out = brain.cognitive_step(cur.grid_2x8x8, explore);
            if (out.predicted_logic_class == cur.target_logic_class) ++ep_correct;

            EnvSample nxt = env_a.next_sample(0);
            float r = MultiModalCognitiveEnv::compute_reward(
                out.chosen_action, cur.target_logic_class, out.predicted_math_value, cur.target_math_value);

            brain.learn_from_experience(out, cur.target_logic_class, cur.target_math_value,
                                        r, nxt.grid_2x8x8, (s + 1 == steps_per_epoch), 0);

            if (ep + 1 == epochs_per_task && s >= 5 && task_a_probes.size() < 60) {
                int cid = std::clamp(cur.target_logic_class, 0, 3);
                task_a_probes.emplace_back(out.integrated_memory_cue, cid);
            }
            cur = nxt;
        }
        brain.sleep_replay_consolidate(12, 16);
        epoch_acc_curve.push_back(100.0 * static_cast<double>(ep_correct) / static_cast<double>(steps_per_epoch));
        if (log) *log << "    [" << name << " s" << seed << "] TaskA epoch " << (ep + 1) << "/" << epochs_per_task
                      << " train_acc=" << std::fixed << std::setprecision(1) << epoch_acc_curve.back() << "%" << std::endl;
    }

    if (brain.cfg.enable_sleep_replay_ewc) {
        brain.sleep_replay_consolidate(25, 20);
        brain.m10_semantic.consolidate_task_anchor();
    }
    double task_a_before = evaluate_semantic_task(brain, task_a_probes);

    // ---------------- PHASE 2: Continual Training on Task B ----------------
    for (size_t ep = 0; ep < epochs_per_task; ++ep) {
        set_cosine_lr(ep);
        env_b.reset_sequence();
        brain.reset_short_term_state();
        EnvSample cur = env_b.next_sample(1);
        size_t ep_correct = 0;

        for (size_t s = 0; s < steps_per_epoch; ++s) {
            bool explore = (ep + 2 < epochs_per_task);
            auto out = brain.cognitive_step(cur.grid_2x8x8, explore);
            if (out.predicted_logic_class == cur.target_logic_class) ++ep_correct;

            EnvSample nxt = env_b.next_sample(1);
            float r = MultiModalCognitiveEnv::compute_reward(
                out.chosen_action, cur.target_logic_class, out.predicted_math_value, cur.target_math_value);

            brain.learn_from_experience(out, cur.target_logic_class, cur.target_math_value,
                                        r, nxt.grid_2x8x8, (s + 1 == steps_per_epoch), 1);

            if (ep + 1 == epochs_per_task && s >= 5 && task_b_probes.size() < 60) {
                int cid = 4 + std::clamp(cur.target_logic_class, 0, 3);
                task_b_probes.emplace_back(out.integrated_memory_cue, cid);
            }
            cur = nxt;
        }
        brain.sleep_replay_consolidate(18, 20);
        epoch_acc_curve.push_back(100.0 * static_cast<double>(ep_correct) / static_cast<double>(steps_per_epoch));
        if (log) *log << "    [" << name << " s" << seed << "] TaskB epoch " << (ep + 1) << "/" << epochs_per_task
                      << " train_acc=" << std::fixed << std::setprecision(1) << epoch_acc_curve.back() << "%" << std::endl;
    }

    // Optional Post-Training Symmetric INT8 Quantization Deployment
    if (quantize_post_training || cfg.enable_int8_quantization) {
        brain.set_all_quantized(true);
    }

    // ---------------- PHASE 3: Held-Out Evaluation & Resource Profiling ----------------
    if (!checkpoint_path.empty()) {
        if (!brain.save_checkpoint(checkpoint_path) && log) *log << "    WARNING: checkpoint save failed: " << checkpoint_path << std::endl;
    }

    BenchmarkMetrics m;
    m.config_name = name;
    m.seed = seed;
    double auc_sum = 0.0;
    for (double a : epoch_acc_curve) auc_sum += a;
    m.learning_auc = auc_sum / static_cast<double>(epoch_acc_curve.size());

    m.task_a_before_acc = task_a_before;
    m.task_a_after_acc = evaluate_semantic_task(brain, task_a_probes);
    m.task_b_after_acc = evaluate_semantic_task(brain, task_b_probes);
    m.forgetting_rate = std::max(0.0, m.task_a_before_acc - m.task_a_after_acc);

    std::vector<std::pair<Vec, int>> all_probes = task_a_probes;
    all_probes.insert(all_probes.end(), task_b_probes.begin(), task_b_probes.end());
    m.episodic_recall_acc = evaluate_episodic_noisy_recall(brain, all_probes);

    // Held-out reasoning, math, RL, metacognition & resource benchmark (160 unseen steps)
    MultiModalCognitiveEnv eval_env(9999 + 17u * seed);
    eval_env.reset_sequence();
    brain.reset_short_term_state();
    brain.tracker.reset();

    const size_t eval_steps = 160;
    size_t logic_hits = 0;
    double math_sq_err = 0.0;
    double total_reward = 0.0;
    double total_depth = 0.0;
    double unc_wrong_sum = 0.0, unc_right_sum = 0.0;
    size_t n_wrong = 0, n_right = 0;

    auto t_start = std::chrono::high_resolution_clock::now();
    for (size_t s = 0; s < eval_steps; ++s) {
        EnvSample samp = eval_env.next_sample(1);
        auto out = brain.cognitive_step(samp.grid_2x8x8, false);
        bool hit = (out.predicted_logic_class == samp.target_logic_class);
        if (hit) {
            ++logic_hits;
            unc_right_sum += out.uncertainty;
            ++n_right;
        } else {
            unc_wrong_sum += out.uncertainty;
            ++n_wrong;
        }
        double merr = static_cast<double>(out.predicted_math_value - samp.target_math_value);
        math_sq_err += merr * merr;
        total_reward += MultiModalCognitiveEnv::compute_reward(
            out.chosen_action, samp.target_logic_class, out.predicted_math_value, samp.target_math_value);
        total_depth += static_cast<double>(out.recursive_steps_used);
    }
    auto t_end = std::chrono::high_resolution_clock::now();
    double elapsed_us = std::chrono::duration<double, std::micro>(t_end - t_start).count();

    m.reasoning_accuracy = 100.0 * static_cast<double>(logic_hits) / static_cast<double>(eval_steps);
    m.math_rmse = std::sqrt(math_sq_err / static_cast<double>(eval_steps));
    m.rl_avg_reward = total_reward / static_cast<double>(eval_steps);
    m.avg_recursive_depth = total_depth / static_cast<double>(eval_steps);
    double mean_unc_w = (n_wrong > 0) ? (unc_wrong_sum / static_cast<double>(n_wrong)) : 0.5;
    double mean_unc_r = (n_right > 0) ? (unc_right_sum / static_cast<double>(n_right)) : 0.3;
    m.uncertainty_err_gap = mean_unc_w - mean_unc_r;

    m.active_kflops_per_step = static_cast<double>(brain.tracker.active_flops.load()) /
                               (1000.0 * static_cast<double>(eval_steps));
    m.compute_savings_pct = 100.0 * brain.tracker.compute_savings_ratio();
    m.activation_sparsity_pct = 100.0 * brain.tracker.sparsity_ratio();
    m.param_memory_kb = static_cast<double>(brain.total_parameter_bytes()) / 1024.0;
    m.avg_latency_us = elapsed_us / static_cast<double>(eval_steps);

    // Held-out Task A behavioural evaluation (after continual training on Task B)
    MultiModalCognitiveEnv eval_env_a(8888 + 17u * seed);
    eval_env_a.reset_sequence();
    brain.reset_short_term_state();
    size_t hits_a = 0;
    for (size_t s = 0; s < eval_steps; ++s) {
        EnvSample samp = eval_env_a.next_sample(0);
        auto out = brain.cognitive_step(samp.grid_2x8x8, false);
        if (out.predicted_logic_class == samp.target_logic_class) ++hits_a;
    }
    m.reasoning_accuracy_task_a = 100.0 * static_cast<double>(hits_a) / static_cast<double>(eval_steps);

    return m;
}

} // namespace neuro
