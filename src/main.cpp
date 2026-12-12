#include "benchmarks.hpp"
#include <filesystem>

using namespace neuro;

namespace {

void verify_trainable_mechanisms() {
    std::cout << "=== [1/3] Verifying Authentic Trainable Neural & Plasticity Mechanisms ===\n";

    // 1. Verify Conv2D + LIF Spiking surrogate gradient learning reduces MSE loss
    Conv2DLayer conv(2, 8, 8, 4, 3, 42);
    LIFSpikingLayer lif(4 * 4 * 4, 8, 4, 43);
    LinearLayer head(8, 2, 44);

    Vec x(128, 0.1f);
    for (size_t i = 10; i < 25; ++i) x[i] = 1.1f;
    Vec target = {0.85f, -0.65f};

    float loss_initial = 0.0f, loss_final = 0.0f;
    for (int iter = 0; iter < 35; ++iter) {
        Vec c_out = conv.forward(x);
        Vec s_out = lif.forward(c_out);
        Vec y = head.forward(s_out);
        float loss = 0.5f * ((y[0] - target[0]) * (y[0] - target[0]) + (y[1] - target[1]) * (y[1] - target[1]));
        if (iter == 0) loss_initial = loss;
        if (iter == 34) loss_final = loss;

        Vec dy = {y[0] - target[0], y[1] - target[1]};
        Vec ds = head.backward(dy);
        Vec dc = lif.backward(ds, true, 1e-4f);
        conv.backward(dc);
        head.adam_step(0.01f);
        lif.adam_step(0.01f);
        conv.adam_step(0.01f);
    }

    // 2. Verify Transformer Multi-Head Self-Attention + Sparse MoE gradient convergence
    TransformerBlock tf(4, 16, 4, 55);
    SparseMoELayer moe(64, 24, 4, 6, 2, 56);
    Vec seq_in(64, 0.25f);
    for (size_t i = 0; i < 64; i += 3) seq_in[i] = -0.6f;
    Vec t_moe = {1.0f, -0.5f, 0.4f, -0.8f};

    float tf_loss_init = 0.0f, tf_loss_fin = 0.0f;
    for (int iter = 0; iter < 35; ++iter) {
        Vec tf_out = tf.forward(seq_in);
        Vec m_out = moe.forward(tf_out);
        float l = 0.0f;
        Vec dm(4);
        for (size_t k = 0; k < 4; ++k) {
            dm[k] = m_out[k] - t_moe[k];
            l += 0.5f * dm[k] * dm[k];
        }
        if (iter == 0) tf_loss_init = l;
        if (iter == 34) tf_loss_fin = l;
        Vec d_tf = moe.backward(dm);
        tf.backward(d_tf);
        moe.adam_step(0.008f);
        tf.adam_step(0.008f);
    }

    std::cout << "  [CNN + LIF Spiking + STDP]   Loss: " << std::fixed << std::setprecision(4)
              << loss_initial << " -> " << loss_final
              << (loss_final < loss_initial * 0.25f ? " [PASS]\n" : " [WARN]\n");
    std::cout << "  [Transformer + Sparse MoE]   Loss: " << tf_loss_init << " -> " << tf_loss_fin
              << (tf_loss_fin < tf_loss_init * 0.25f ? " [PASS]\n\n" : " [WARN]\n\n");
}

void print_module_registry(const DistributedCognitiveArchitecture& arch) {
    std::cout << "=== [2/3] Registered 16 Brain-Inspired Functional Modules (OOP Hierarchy) ===\n";
    for (const CognitiveModule* m : arch.modules) {
        std::cout << "  [" << m->id() << "] " << std::left << std::setw(34) << m->name()
                  << " | Tier " << static_cast<int>(m->tier())
                  << " | Region: " << m->brain_region()
                  << " (" << m->memory_bytes() << " B)\n";
    }
    std::cout << "  * Epistemological Boundary: Strict separation of [Scientific Fact], [Theoretical Hypothesis], "
                 "and [Engineering Analogy]. Zero consciousness or AGI claims.\n\n";
}

struct MetricField {
    const char* name;
    double BenchmarkMetrics::*ptr;
};

const std::vector<MetricField>& metric_fields() {
    static const std::vector<MetricField> f = {
        {"reasoning_accuracy", &BenchmarkMetrics::reasoning_accuracy},
        {"reasoning_accuracy_task_a", &BenchmarkMetrics::reasoning_accuracy_task_a},
        {"math_rmse", &BenchmarkMetrics::math_rmse},
        {"rl_avg_reward", &BenchmarkMetrics::rl_avg_reward},
        {"learning_auc", &BenchmarkMetrics::learning_auc},
        {"episodic_recall_acc", &BenchmarkMetrics::episodic_recall_acc},
        {"task_a_before_acc", &BenchmarkMetrics::task_a_before_acc},
        {"task_a_after_acc", &BenchmarkMetrics::task_a_after_acc},
        {"task_b_after_acc", &BenchmarkMetrics::task_b_after_acc},
        {"forgetting_rate", &BenchmarkMetrics::forgetting_rate},
        {"avg_recursive_depth", &BenchmarkMetrics::avg_recursive_depth},
        {"uncertainty_err_gap", &BenchmarkMetrics::uncertainty_err_gap},
        {"active_kflops_per_step", &BenchmarkMetrics::active_kflops_per_step},
        {"compute_savings_pct", &BenchmarkMetrics::compute_savings_pct},
        {"activation_sparsity_pct", &BenchmarkMetrics::activation_sparsity_pct},
        {"param_memory_kb", &BenchmarkMetrics::param_memory_kb},
        {"avg_latency_us", &BenchmarkMetrics::avg_latency_us},
    };
    return f;
}

std::vector<std::string> split(const std::string& s, char d) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, d)) out.push_back(item);
    return out;
}

// Per-run results file doubles as a run-level resume checkpoint.
std::vector<BenchmarkMetrics> load_completed_runs(const std::string& path) {
    std::vector<BenchmarkMetrics> runs;
    std::ifstream f(path);
    std::string line;
    if (!std::getline(f, line)) return runs; // header
    while (std::getline(f, line)) {
        auto cols = split(line, ',');
        if (cols.size() != 2 + metric_fields().size()) continue;
        BenchmarkMetrics m;
        m.config_name = cols[0];
        m.seed = static_cast<uint32_t>(std::stoul(cols[1]));
        for (size_t i = 0; i < metric_fields().size(); ++i) m.*(metric_fields()[i].ptr) = std::stod(cols[2 + i]);
        runs.push_back(m);
    }
    return runs;
}

void append_run(const std::string& path, const BenchmarkMetrics& m) {
    bool exists = std::filesystem::exists(path);
    std::ofstream f(path, std::ios::app);
    if (!exists) {
        f << "config,seed";
        for (const auto& mf : metric_fields()) f << "," << mf.name;
        f << "\n";
    }
    f << m.config_name << "," << m.seed << std::setprecision(8);
    for (const auto& mf : metric_fields()) f << "," << m.*(mf.ptr);
    f << "\n";
}

double t_crit_95(size_t n) {
    static const double t[] = {0, 12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262};
    if (n < 2) return 0.0;
    return (n - 1 < 10) ? t[n - 1] : 1.96;
}

void save_summary(const std::vector<std::string>& order, const std::vector<BenchmarkMetrics>& runs,
                  const std::string& out_dir) {
    std::ofstream csv(out_dir + "/summary_mean_std.csv");
    std::ofstream js(out_dir + "/summary_mean_std.json");
    csv << "config,n_seeds,metric,mean,std,ci95_half_width\n";
    js << "[\n";
    bool first_cfg = true;
    for (const auto& name : order) {
        std::vector<const BenchmarkMetrics*> rs;
        for (const auto& r : runs) if (r.config_name == name) rs.push_back(&r);
        if (rs.empty()) continue;
        size_t n = rs.size();
        js << (first_cfg ? "" : ",\n") << "  {\"config\": \"" << name << "\", \"n_seeds\": " << n << ", \"metrics\": {";
        first_cfg = false;
        bool first_m = true;
        for (const auto& mf : metric_fields()) {
            double mean = 0.0;
            for (auto* r : rs) mean += r->*(mf.ptr);
            mean /= static_cast<double>(n);
            double var = 0.0;
            for (auto* r : rs) var += (r->*(mf.ptr) - mean) * (r->*(mf.ptr) - mean);
            double sd = (n > 1) ? std::sqrt(var / static_cast<double>(n - 1)) : 0.0;
            double ci = t_crit_95(n) * sd / std::sqrt(static_cast<double>(n));
            csv << name << "," << n << "," << mf.name << "," << mean << "," << sd << "," << ci << "\n";
            js << (first_m ? "" : ", ") << "\"" << mf.name << "\": {\"mean\": " << mean << ", \"std\": " << sd
               << ", \"ci95\": " << ci << "}";
            first_m = false;
        }
        js << "}}";
    }
    js << "\n]\n";
}

void verify_checkpoint_roundtrip(const std::string& dir) {
    DistributedCognitiveArchitecture a;
    init_seed_salt() = 5;
    DistributedCognitiveArchitecture b;
    init_seed_salt() = 0;
    std::string p = dir + "/roundtrip_test.bin";
    double ca = a.param_checksum(), cb_before = b.param_checksum();
    bool ok = a.save_checkpoint(p) && b.load_checkpoint(p);
    double cb_after = b.param_checksum();
    std::cout << "  [Checkpoint] save/load round trip: " << (ok && ca == cb_after && ca != cb_before ? "PASS" : "FAIL")
              << " (" << a.collect_params().size() << " tensors)\n";
    std::filesystem::remove(p);
}

struct ExpSpec {
    std::string name;
    CognitiveConfig cfg;
    bool post_int8;
};

std::vector<ExpSpec> build_specs() {
    std::vector<ExpSpec> specs;
    specs.push_back({"1_Full_16Mod_FP32", CognitiveConfig{}, false});
    specs.push_back({"2_Full_16Mod_INT8", CognitiveConfig{}, true});
    { CognitiveConfig c; c.enable_sn_dynamic_alloc = false; specs.push_back({"3_No_SN_DynamicAlloc", c, false}); }
    { CognitiveConfig c; c.enable_dmn_associative = false; specs.push_back({"4_No_DMN_Associative", c, false}); }
    // GWS ablation now ONLY removes the broadcast/competition path; WM->CEN is ablated separately (config 10).
    { CognitiveConfig c; c.enable_gws_broadcast = false; specs.push_back({"5_No_GWS_Broadcast", c, false}); }
    { CognitiveConfig c; c.enable_sleep_replay_ewc = false; specs.push_back({"6_No_SleepReplay_EWC", c, false}); }
    { CognitiveConfig c; c.enable_hebbian_pred_coding = false; specs.push_back({"7_No_Hebbian_PredCode", c, false}); }
    { CognitiveConfig c; c.enable_metacog_recursion = false; specs.push_back({"8_No_Metacog_FixedD1", c, false}); }
    {
        CognitiveConfig c;
        c.enable_sparse_moe_kwta = false;
        c.enable_shared_weights = false;
        c.enable_sn_dynamic_alloc = false;
        c.force_max_depth = true;
        specs.push_back({"9_Dense_Unshared_MaxD", c, false});
    }
    { CognitiveConfig c; c.enable_wm_to_cen = false; specs.push_back({"10_No_WM_to_CEN", c, false}); }
    { CognitiveConfig c; c.enable_stratified_eviction = false; specs.push_back({"11_No_Stratified_Evict", c, false}); }
    return specs;
}

} // namespace

int main(int argc, char** argv) {
    size_t epochs = 16, steps = 85, n_seeds = 1;
    uint32_t seed_start = 0;
    std::string out_dir = "/home/antigravity/neuro_cog_arch/results";
    bool skip_checks = false;
    std::string config_filter;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--epochs") epochs = std::stoul(next());
        else if (a == "--steps") steps = std::stoul(next());
        else if (a == "--seeds") n_seeds = std::stoul(next());
        else if (a == "--seed-start") seed_start = static_cast<uint32_t>(std::stoul(next()));
        else if (a == "--out") out_dir = next();
        else if (a == "--configs") config_filter = next();
        else if (a == "--skip-checks") skip_checks = true;
        else if (a == "--task-cue") MultiModalCognitiveEnv::task_cue = true;
        else if (a == "--help") {
            std::cout << "Usage: neuro_cog_arch [--epochs N] [--steps N] [--seeds N] [--seed-start S] "
                         "[--out DIR] [--configs 1,3,5] [--skip-checks] [--task-cue]\n";
            return 0;
        }
    }
    std::filesystem::create_directories(out_dir + "/checkpoints");

    if (!skip_checks) {
        verify_trainable_mechanisms();
        verify_checkpoint_roundtrip(out_dir);
        DistributedCognitiveArchitecture inspect_arch;
        print_module_registry(inspect_arch);
    }

    auto specs = build_specs();
    if (!config_filter.empty()) {
        std::vector<ExpSpec> sel;
        for (const auto& tok : split(config_filter, ',')) {
            size_t idx = std::stoul(tok);
            if (idx >= 1 && idx <= specs.size()) sel.push_back(specs[idx - 1]);
        }
        specs = sel;
    }

    const std::string runs_path = out_dir + "/runs_per_seed.csv";
    std::vector<BenchmarkMetrics> runs = load_completed_runs(runs_path);
    std::cout << "=== Training: " << specs.size() << " configs x " << n_seeds << " seeds, " << epochs
              << " epochs/task x " << steps << " steps/epoch; task_cue=" << MultiModalCognitiveEnv::task_cue << "; " << runs.size() << " runs already completed (resume) ===\n"
              << std::flush;

    auto t0 = std::chrono::steady_clock::now();
    for (uint32_t sd = seed_start; sd < seed_start + n_seeds; ++sd) {
        for (const auto& sp : specs) {
            bool done = false;
            for (const auto& r : runs) if (r.config_name == sp.name && r.seed == sd) done = true;
            if (done) { std::cout << "  -> skip " << sp.name << " seed " << sd << " (already done)\n"; continue; }

            std::string ckpt = out_dir + "/checkpoints/" + sp.name + "_s" + std::to_string(sd) + ".bin";
            BenchmarkMetrics res = run_experiment(sp.name, sp.cfg, sp.post_int8, epochs, steps, sd, ckpt, &std::cout);
            runs.push_back(res);
            append_run(runs_path, res);
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::cout << "  -> Finished " << std::left << std::setw(24) << res.config_name << " seed " << sd
                      << std::fixed << std::setprecision(1)
                      << " | AccB " << res.reasoning_accuracy << "% | AccA " << res.reasoning_accuracy_task_a
                      << "% | RMSE " << std::setprecision(3) << res.math_rmse << std::setprecision(1)
                      << " | Episodic " << res.episodic_recall_acc << "% | Forget " << res.forgetting_rate
                      << "% | kFLOPs " << res.active_kflops_per_step << " | elapsed " << el << "s\n" << std::flush;
            std::cout.unsetf(std::ios::fixed);
        }
    }

    std::vector<std::string> order;
    for (const auto& sp : build_specs()) order.push_back(sp.name);
    save_summary(order, runs, out_dir);
    std::cout << "\nSaved per-seed results to " << runs_path << "\nSaved mean/std/CI95 to " << out_dir
              << "/summary_mean_std.{csv,json}\nCheckpoints in " << out_dir << "/checkpoints/\nTRAINING_COMPLETE\n";
    return 0;
}
