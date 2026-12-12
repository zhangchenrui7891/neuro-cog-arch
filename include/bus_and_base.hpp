#pragma once
#include "neural_ops.hpp"
#include <condition_variable>
#include <functional>
#include <future>
#include <map>
#include <mutex>
#include <queue>
#include <thread>

namespace neuro {

enum class HierarchyTier {
    TIER0_LOW_PERCEPTION = 0,
    TIER1_MID_FEATURE_ROUTING = 1,
    TIER2_MEMORY_WORLD_DYNAMICS = 2,
    TIER3_HIGH_REASONING_ACTION = 3,
    TIER4_TRINETWORK_METACOGNITION = 4
};

// Strict 3-tier epistemological classification preventing anthropomorphism or consciousness claims
struct EpistemicMetadata {
    std::string scientific_fact;        // Empirically established neurobiology
    std::string theoretical_hypothesis; // Cognitive/computational neuroscience theory
    std::string engineering_analogy;    // Mathematical/software approximation & non-claims
};

// Runtime & ablation switches
struct CognitiveConfig {
    bool enable_sn_dynamic_alloc{true};    // Salience hot/cold zone gating & compute allocation
    bool enable_dmn_associative{true};     // DMN episodic recombination & world-model imagination
    bool enable_gws_broadcast{true};       // Global Workspace competitive ignition & feedback
    bool enable_sleep_replay_ewc{true};    // Hippocampal sleep replay + EWC semantic consolidation
    bool enable_hebbian_pred_coding{true}; // Local Oja Hebbian/STDP + Predictive Coding error loop
    bool enable_metacog_recursion{true};   // Recursive depth control, multi-path & uncertainty check
    bool enable_sparse_moe_kwta{true};     // k-WTA sparse activations + Top-K Sparse MoE routing
    bool enable_shared_weights{true};      // Shared weights across recursive CEN steps
    bool enable_int8_quantization{false};  // INT8 symmetric quantized inference mode
    bool force_max_depth{false};           // Force all recursive steps without early metacognitive halt
    bool enable_wm_to_cen{true};           // Direct PFC working-memory input to CEN (ablated separately from GWS)
    bool enable_stratified_eviction{true}; // Task-stratified hippocampal eviction (ablated separately from sleep replay/EWC)

    size_t latent_dim{32};
    size_t max_recursive_depth{4};
    float uncertainty_halt_threshold{0.42f};
    float kwta_active_ratio{0.50f};
    float base_lr{0.005f};
    float ewc_lambda{12.0f};
};

struct MessagePacket {
    std::string sender_id;
    std::string topic;
    float salience{0.5f};
    float uncertainty{0.5f};
    Vec payload;
};

// Distributed Asynchronous Thread-Pool & Publish-Subscribe Message Bus
class DistributedMessageBus {
private:
    std::vector<std::thread> workers_;
    std::queue<std::function<void()>> tasks_;
    mutable std::mutex queue_mtx_;
    std::condition_variable cv_;
    bool stop_{false};

    mutable std::mutex bus_mtx_;
    std::map<std::string, MessagePacket> latest_topic_packets_;
    std::vector<MessagePacket> competition_inbox_;

public:
    explicit DistributedMessageBus(size_t num_threads = 2) {
        size_t n = std::max<size_t>(2, num_threads);
        for (size_t i = 0; i < n; ++i) {
            workers_.emplace_back([this]() {
                while (true) {
                    std::function<void()> task;
                    {
                        std::unique_lock<std::mutex> lk(queue_mtx_);
                        cv_.wait(lk, [this]() { return stop_ || !tasks_.empty(); });
                        if (stop_ && tasks_.empty()) return;
                        task = std::move(tasks_.front());
                        tasks_.pop();
                    }
                    task();
                }
            });
        }
    }

    ~DistributedMessageBus() {
        {
            std::lock_guard<std::mutex> lk(queue_mtx_);
            stop_ = true;
        }
        cv_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
    }

    template <typename F>
    auto submit_async(F&& f) -> std::future<decltype(f())> {
        using Ret = decltype(f());
        auto pkg = std::make_shared<std::packaged_task<Ret()>>(std::forward<F>(f));
        std::future<Ret> fut = pkg->get_future();
        {
            std::lock_guard<std::mutex> lk(queue_mtx_);
            tasks_.emplace([pkg]() { (*pkg)(); });
        }
        cv_.notify_one();
        return fut;
    }

    void publish(const MessagePacket& pkt, bool submit_to_gws_competition = false,
                 ResourceTracker* tracker = nullptr) {
        std::lock_guard<std::mutex> lk(bus_mtx_);
        latest_topic_packets_[pkt.topic] = pkt;
        if (submit_to_gws_competition) {
            competition_inbox_.push_back(pkt);
        }
        if (tracker) {
            tracker->bus_messages.fetch_add(1, std::memory_order_relaxed);
        }
    }

    MessagePacket read_topic(const std::string& topic, size_t fallback_dim = 32) const {
        std::lock_guard<std::mutex> lk(bus_mtx_);
        auto it = latest_topic_packets_.find(topic);
        if (it != latest_topic_packets_.end()) return it->second;
        return MessagePacket{"none", topic, 0.0f, 1.0f, zeros(fallback_dim)};
    }

    std::vector<MessagePacket> drain_gws_candidates() {
        std::lock_guard<std::mutex> lk(bus_mtx_);
        std::vector<MessagePacket> out;
        out.swap(competition_inbox_);
        return out;
    }

    void clear_cycle() {
        std::lock_guard<std::mutex> lk(bus_mtx_);
        competition_inbox_.clear();
    }
};

// Polymorphic OOP Abstract Base Class for all 16 Brain-Inspired Functional Modules
class CognitiveModule {
protected:
    std::string id_;
    std::string name_;
    std::string brain_region_;
    HierarchyTier tier_;
    EpistemicMetadata epistemic_;
    Vec gws_feedback_state_;
    bool active_in_cycle_{true};

public:
    CognitiveModule(std::string id, std::string name, std::string region,
                    HierarchyTier tier, EpistemicMetadata epi, size_t latent_dim = 32)
        : id_(std::move(id)),
          name_(std::move(name)),
          brain_region_(std::move(region)),
          tier_(tier),
          epistemic_(std::move(epi)),
          gws_feedback_state_(latent_dim, 0.0f) {}

    virtual ~CognitiveModule() = default;

    const std::string& id() const { return id_; }
    const std::string& name() const { return name_; }
    const std::string& brain_region() const { return brain_region_; }
    HierarchyTier tier() const { return tier_; }
    const EpistemicMetadata& epistemic() const { return epistemic_; }
    bool is_active() const { return active_in_cycle_; }
    void set_active(bool act) { active_in_cycle_ = act; }

    virtual Vec forward_step(const Vec& input, const CognitiveConfig& cfg,
                             ResourceTracker* tracker) = 0;

    virtual void receive_gws_broadcast(const MessagePacket& broadcast_pkt) {
        gws_feedback_state_ = broadcast_pkt.payload;
    }

    virtual void set_quantized(bool enable) = 0;
    virtual size_t memory_bytes() const = 0;
};

} // namespace neuro
