#pragma once

#include "engine/kv_pool.h"
#include "models/common/batch.h"
#include "seppia/draft.h"
#include "seppia/engine.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>
#include <vector>

namespace seppia::models {
class ModelRuntime;
}

namespace seppia::plan {

struct PoolPlanInput {
    models::BatchSpec spec{};
    draft::SlotCaps draft_caps{};
    int requested_max_batch_slots = 0;
    int target_ctx_tokens = 0;
    std::size_t free_vram_bytes = 0;
    std::size_t vram_reserve_bytes = std::size_t{320} << 20;
    std::size_t host_ram_available_bytes = 0;
    std::size_t host_ram_headroom_bytes = std::size_t{512} << 20;
    bool kv_grow = true;
    bool use_multi_slot_spec = true;
};

struct PoolPlanResult {
    models::PoolConfig pool{};
    int fitted_neural_slots = 0;
    int fitted_suffix_slots = 0;
    bool spec_verify_vram_clamped = false;
    bool suffix_slots_ram_clamped = false;
};
static_assert(std::is_trivially_copyable_v<PoolPlanInput>);
static_assert(std::is_trivially_copyable_v<PoolPlanResult>);

struct RuntimePoolOptions {
    int requested_max_batch_slots = 0;
    int plan_recommended_max_slots = 0;
    int target_ctx_tokens = 0;
    std::size_t free_vram_bytes = 0;
    std::size_t vram_floor_bytes = 0;
    std::size_t host_ram_available_bytes = 0;
    bool kv_grow = true;
    bool use_multi_slot_spec = true;
};
static_assert(std::is_trivially_copyable_v<RuntimePoolOptions>);

PoolPlanResult pool(const PoolPlanInput& in) noexcept;

PoolPlanResult init_runtime_pool(models::ModelRuntime& runtime, draft::Drafter* drafter,
                                 const RuntimePoolOptions& opts);

void validate(const Prompt& prompt, int max_new_tokens, const Sampling& sampling,
              int max_ctx_tokens, int prefill_chunk_tokens, bool has_vision, int vision_tile_px,
              bool supports_logprobs);

bool can_admit(const KvPoolStats& stats, int page_tokens, int unmatched_tokens,
               int headroom_tokens = 256, double max_active_kv_ratio = 0.92) noexcept;

int32_t slot(int max_slots, std::span<const bool> slot_occupied) noexcept;

struct ChunkInput {
    int start_pos = 0;
    int prompt_tokens = 0;
    int prefill_chunk_tokens = 2048;
    int active_decode_slots = 0;
    int itl_target_ms = 0;
    double measured_prefill_tok_s = 0.0;
    double measured_decode_ms = 0.0;
    int vision_tile_px = 40;
    std::span<const PromptImage> images{};
};

int chunk_tokens(const ChunkInput& in) noexcept;

bool should_yield(int active_remaining_tokens, int waiting_min_tokens, int yields_so_far,
                  int max_yields = 2) noexcept;

int32_t victim(std::span<const KvSlotSnapshot> active_slots) noexcept;
int32_t victim_cost_aware(std::span<const KvSlotSnapshot> active_slots) noexcept;

std::vector<int32_t> resume_penalties(std::span<const int32_t> prompt_ids,
                                      std::span<const int32_t> committed_gen,
                                      int repeat_last_n);

// Unified Comm + Recompute + VRAM Offloading Cost Models.
struct RestoreCostInput {
    int l1_reused_tokens = 0;
    int tier_matched_tokens = 0;
    int page_tokens = 16;
    std::size_t slot_state_bytes = 0;
    std::size_t kv_page_bytes = 0;
    bool is_disk = false;
    double restore_gb_s = 0.0;
    double prefill_tok_s = 0.0;
    int active_decode_slots = 0;
    double itl_externality_beta = 0.75;
    bool delta_restore_enabled = false;
};
static_assert(std::is_trivially_copyable_v<RestoreCostInput>);

struct RestoreCostDecision {
    bool should_restore = false;
    double comm_s = 0.0;
    double recompute_s = 0.0;
};
static_assert(std::is_trivially_copyable_v<RestoreCostDecision>);

RestoreCostDecision evaluate_parked_restore(const RestoreCostInput& in) noexcept;

struct JointPlanInput {
    std::size_t usable_vram_bytes = 0;
    std::size_t usable_pin_ram_bytes = 0;
    std::size_t ple_bytes = 0;
    std::size_t kv_page_bytes = 168960;
    std::size_t checkpoint_bytes = std::size_t{66} << 20;
    std::size_t slot_state_bytes = std::size_t{67} << 20;
    std::size_t verify_row_bytes = std::size_t{4} << 20;
    std::size_t safety_headroom_bytes = std::size_t{6} << 30;
    int target_concurrency = 8;
    int target_ctx_tokens = 262144;
    int page_tokens = 16;
    int max_checkpoint_slots = 256;
    double prefix_share_ratio = 0.45;
    double prefill_tok_s = 14000.0;
    double pcie_gb_s = 24.0;
    double expected_decode_steps_s = 120.0;
    double itl_externality_beta = 0.75;
};
static_assert(std::is_trivially_copyable_v<JointPlanInput>);

struct JointPlanResult {
    bool feasible = false;
    bool place_ple_in_vram = false;
    int reserved_kv_pages = 0;
    int checkpoint_slots = 0;
    int max_spec_verify_rows = 64;
    std::size_t host_kv_budget_bytes = 0;
    double shadow_price_ms_per_gib = 0.0;
    double expected_utility_ms_s = 0.0;
};
static_assert(std::is_trivially_copyable_v<JointPlanResult>);

JointPlanResult solve_joint_plan(const JointPlanInput& in) noexcept;

struct OffloadPlanInput {
    std::size_t free_vram_bytes = 0;
    std::size_t ple_bytes = 0;
    std::size_t target_pool_vram_bytes = 0;
    std::size_t safety_headroom_bytes = std::size_t{6} << 30;
    double pcie_gb_s = 24.0;
    double prefill_tok_s = 12000.0;
    double expected_decode_steps_per_sec = 400.0;
    int ple_heads = 128;
    int ple_head_bytes = 72;
};
static_assert(std::is_trivially_copyable_v<OffloadPlanInput>);

struct OffloadPlanResult {
    bool place_ple_in_vram = false;
    double ple_pcie_saved_ms_per_s = 0.0;
    std::size_t remaining_vram_after_plan = 0;
};
static_assert(std::is_trivially_copyable_v<OffloadPlanResult>);

OffloadPlanResult plan_offload(const OffloadPlanInput& in) noexcept;

}  // namespace seppia::plan
