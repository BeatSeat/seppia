#include "engine/loop.h"

#include "core/check.h"
#include "core/math.h"
#include "core/perf.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace seppia::engine {
namespace {

constexpr int k_interleave_high_decode_slots = 16;

int image_tokens_for(const PromptImage& img, int tile_px) noexcept {
    if (img.height_px <= 0 || img.width_px <= 0 || tile_px <= 0) return 0;
    return math::ceil_div(img.height_px, tile_px) * math::ceil_div(img.width_px, tile_px);
}

KvPoolConfig make_pool_config(const models::BatchSpec& spec, kv::Format kv_fmt,
                              tier::CacheIsolation isolation) noexcept {
    KvPoolConfig cfg{};
    cfg.page_tokens = spec.page_tokens > 0 ? spec.page_tokens : 16;
    cfg.min_prefix_align_tokens =
        spec.min_prefix_align_tokens >= cfg.page_tokens ? spec.min_prefix_align_tokens : cfg.page_tokens;
    cfg.max_slots = std::clamp(spec.max_slots, 1, models::k_max_active_slots);
    cfg.reserved_max_pages = std::max(1, spec.max_kv_pages);
    cfg.mapped_pages = std::clamp(spec.mapped_kv_pages, 0, cfg.reserved_max_pages);
    cfg.grow_step_pages = std::max(1, std::min(512, cfg.reserved_max_pages));
    cfg.checkpoint_slots = std::max(0, spec.checkpoint_slots);
    cfg.branch_mode = spec.branch_mode;
    cfg.isolation = isolation;
    cfg.kv_format = kv_fmt;
    return cfg;
}

}  // namespace

Loop::Loop(models::ModelRuntime& runtime, draft::Drafter* drafter, tier::Store* store,
           const LoopConfig& config, LoopHostOps ops, ClockFn clock)
    : runtime_(runtime),
      drafter_(drafter),
      store_(store),
      cfg_(config),
      ops_(std::move(ops)),
      clock_(std::move(clock)),
      batch_spec_(runtime.batch_spec()),
      kv_pool_(make_pool_config(batch_spec_, runtime.kv_format(), config.cache_isolation)) {
    reload_tier_index();
    if (store_ != nullptr && ops_.snapshot_pages_to_bytes != nullptr) {
        bg_park_worker_ = std::thread([this] { bg_park_main(); });
    }
    worker_ = std::thread([this] { worker_main(); });
}

Loop::~Loop() noexcept { stop(); }

void Loop::stop() noexcept {
    {
        std::lock_guard lock(mu_);
        if (stopping_) return;
        stopping_ = true;
    }
    cv_.notify_all();
    if (worker_.joinable()) worker_.join();
    stop_bg_park();
    grammar_worker_.reset();
}

std::chrono::steady_clock::time_point Loop::now() const {
    return clock_ ? clock_() : std::chrono::steady_clock::now();
}

GenerateStats Loop::generate(
    const Prompt& prompt, int max_new_tokens, const Sampling& sampling,
    std::span<const int32_t> stop_ids,
    const std::function<bool(std::span<const int32_t>)>& on_tokens, CancelToken cancel,
    const std::function<void(int reused_tokens, int cache_created_tokens)>& on_prefill,
    const std::function<void(std::span<const TokenLogprob>)>& on_token_logprobs,
    const std::function<void(int done, int total)>& on_prefill_progress) {
    plan::validate(prompt, max_new_tokens, sampling, runtime_.max_ctx_tokens(),
                   cfg_.prefill_chunk_tokens, runtime_.has_vision(), runtime_.vision_tile_px(),
                   runtime_.supports_logprobs());

    auto req = std::make_shared<Request>();
    req->prompt_ids.assign(prompt.ids.begin(), prompt.ids.end());
    req->images.assign(prompt.images.begin(), prompt.images.end());
    if (!req->images.empty()) {
        req->image_digests = compute_image_digests(req->images, runtime_.vision_tile_px());
    }
    req->checkpoint_splits = prompt.checkpoint_splits;
    req->checkpoint_split_count = std::clamp(prompt.checkpoint_split_count, 0, 4);
    req->tenant_ns = prompt.tenant_ns;
    req->max_new_tokens = max_new_tokens;
    req->sampling = sampling;
    if (!sampling.forced.empty()) {
        req->forced_owned.assign(sampling.forced.begin(), sampling.forced.end());
        req->sampling.forced = req->forced_owned;
    }
    req->stop_ids.assign(stop_ids.begin(), stop_ids.end());
    req->on_tokens = on_tokens;
    req->cancel = cancel;
    req->on_prefill = on_prefill;
    req->on_token_logprobs = on_token_logprobs;
    req->on_prefill_progress = on_prefill_progress;
    req->resolved_seed = models::resolve_seed(sampling.seed);
    req->stats.prompt_tokens = static_cast<int>(req->prompt_ids.size());
    req->submitted_at = now();

    {
        std::lock_guard lock(mu_);
        if (stopping_) throw std::runtime_error("engine::Loop: loop stopped");
        req->id = next_req_id_++;
        waiting_.push_back(req);
        waiting_count_.store(static_cast<int>(waiting_.size()), std::memory_order_release);
    }
    cv_.notify_one();

    std::unique_lock done_lock(req->done_mu);
    req->done_cv.wait(done_lock, [&] { return req->done; });
    if (req->error) std::rethrow_exception(req->error);
    return req->stats;
}

WarmStats Loop::warm_prefix(std::span<const int32_t> prefix, uint64_t tenant_ns) {
    if (prefix.empty()) throw std::invalid_argument("engine::Loop::warm_prefix: prefix is empty");
    if (static_cast<int>(prefix.size()) >= runtime_.max_ctx_tokens()) {
        throw std::invalid_argument("engine::Loop::warm_prefix: prefix exceeds max_ctx_tokens");
    }
    auto req = std::make_shared<Request>();
    req->prompt_ids.assign(prefix.begin(), prefix.end());
    req->tenant_ns = tenant_ns;
    req->max_new_tokens = 0;
    req->resolved_seed = models::resolve_seed(std::nullopt);
    req->is_warm_only = true;
    req->stats.prompt_tokens = static_cast<int>(req->prompt_ids.size());
    req->submitted_at = now();
    {
        std::lock_guard lock(mu_);
        if (stopping_) throw std::runtime_error("engine::Loop: loop stopped");
        req->id = next_req_id_++;
        waiting_.push_back(req);
    }
    cv_.notify_one();
    std::unique_lock done_lock(req->done_mu);
    req->done_cv.wait(done_lock, [&] { return req->done; });
    if (req->error) std::rethrow_exception(req->error);
    WarmStats out = req->warm_stats;
    out.prefix_tokens = req->stats.prompt_tokens;
    out.reused_tokens = req->stats.reused_tokens;
    out.reuse = req->stats.reuse;
    out.prefill_s = req->stats.prefill_s;
    if (store_ != nullptr) out.parking = store_->stats();
    return out;
}

void Loop::clear_caches(tier::TierMask mask) {
    auto cmd = std::make_shared<ControlCmd>();
    cmd->kind = ControlCmd::Kind::clear_caches;
    cmd->mask = mask;
    {
        std::lock_guard lock(mu_);
        if (stopping_) return;
        control_cmds_.push_back(cmd);
    }
    cv_.notify_one();
    std::unique_lock lk(cmd->mu);
    cmd->cv.wait(lk, [&] { return cmd->done; });
    if (cmd->error) std::rethrow_exception(cmd->error);
}

LoopStats Loop::stats() const {
    const KvPoolStats ks = kv_pool_.stats();
    return LoopStats{
        active_request_count_.load(std::memory_order_relaxed),
        ks.max_slots,
        used_ctx_tokens_.load(std::memory_order_relaxed),
        ks.preemptions,
        ks,
    };
}

void Loop::reset_slot_and_drafter(int32_t slot_id) noexcept {
    if (slot_id < 0) return;
    try {
        runtime_.reset_slot(slot_id);
    } catch (...) {
    }
    if (drafter_ != nullptr) {
        try {
            drafter_->reset_slot(slot_id, runtime_.stream());
        } catch (...) {
        }
    }
}

void Loop::sync_slot_pages(int32_t slot_id) {
    const std::vector<int32_t> pages = kv_pool_.slot_pages(slot_id);
    runtime_.set_slot_pages(slot_id, pages);
}

void Loop::sync_slot_pages_trimmed(int32_t slot_id, int prev_pages) {
    std::vector<int32_t> pages = kv_pool_.slot_pages(slot_id);
    const int cur = static_cast<int>(pages.size());
    if (prev_pages > cur) {
        pages.resize(static_cast<std::size_t>(prev_pages), -1);
    }
    runtime_.set_slot_pages(slot_id, pages);
}

bool Loop::is_identity_pages(std::span<const int32_t> pages) noexcept {
    for (std::size_t i = 0; i < pages.size(); ++i) {
        if (pages[i] != static_cast<int32_t>(i)) return false;
    }
    return true;
}

void Loop::seal_and_sync(ActiveReq& ar, bool force_seal_tail) {
    const int raw_kv = (ar.is_prefilling || ar.req->committed_gen.empty())
                           ? ar.seq_tokens
                           : std::max(0, ar.seq_tokens - 1);
    const int kv_tokens = std::clamp(raw_kv, 0, static_cast<int>(ar.all_tokens.size()));
    const KvSealResult sr = kv_pool_.seal_pages(
        ar.slot_id,
        std::span<const int32_t>(ar.all_tokens.data(), static_cast<std::size_t>(kv_tokens)),
        ar.req->image_digests, force_seal_tail);
    if (sr.deduplicated_pages > 0) sync_slot_pages(ar.slot_id);
}

void Loop::maybe_save_decode_checkpoint(ActiveReq& ar) {
    if (ar.is_prefilling || cfg_.cache_isolation == tier::CacheIsolation::off ||
        batch_spec_.branch_mode != models::BranchMode::checkpointed ||
        batch_spec_.checkpoint_slots <= 0) {
        return;
    }
    const int page_tokens = kv_pool_.config().page_tokens;
    const int kv_tokens = ar.kv_synced_tokens;
    constexpr int k_decode_ckpt_stride_tokens = 256;
    if (kv_tokens < page_tokens || (kv_tokens % page_tokens) != 0 ||
        kv_tokens > static_cast<int>(ar.all_tokens.size()) ||
        kv_tokens < ar.highest_saved_split + k_decode_ckpt_stride_tokens) {
        return;
    }
    const std::span<const int32_t> prefix(ar.all_tokens.data(),
                                          static_cast<std::size_t>(kv_tokens));
    const auto ck =
        kv_pool_.attach_checkpoint(ar.slot_id, prefix, ar.req->image_digests, false);
    if (ck.evicted.has_value()) {
        const uint64_t eff_tenant =
            cfg_.cache_isolation == tier::CacheIsolation::tenant ? ar.req->tenant_ns : 0ULL;
        const bool superseded_by_new =
            ck.evicted->tenant_ns == eff_tenant &&
            ck.evicted->tokens.size() <= prefix.size() &&
            std::equal(ck.evicted->tokens.begin(), ck.evicted->tokens.end(), prefix.begin()) &&
            ck.evicted->image_digests.size() <= ar.req->image_digests.size() &&
            std::equal(ck.evicted->image_digests.begin(), ck.evicted->image_digests.end(),
                       ar.req->image_digests.begin());
        if (!superseded_by_new) park_evicted_checkpoint(*ck.evicted);
    }
    if (ck.checkpoint_slot >= 0) {
        runtime_.copy_slot(models::SlotRef{ck.checkpoint_slot, models::SlotKind::checkpoint},
                           models::SlotRef{ar.slot_id, models::SlotKind::active});
        ar.highest_saved_split = std::max(ar.highest_saved_split, kv_tokens);
    }
}

void Loop::ensure_sealkv_private_page(ActiveReq& ar) {
    if (!kv::is_sealed(runtime_.kv_format())) return;
    if (ar.seq_tokens < kv::k_seal_distance_tokens) return;
    const int page_tokens = kv_pool_.config().page_tokens;
    const int logical_page = (ar.seq_tokens - kv::k_seal_distance_tokens) / page_tokens;
    const std::vector<int32_t> pages = kv_pool_.slot_pages(ar.slot_id);
    if (logical_page < 0 || logical_page >= static_cast<int>(pages.size())) return;
    if (kv_pool_.page_refcount(pages[static_cast<std::size_t>(logical_page)]) <= 1) return;
    const KvCowResult cow = kv_pool_.cow_page(ar.slot_id, logical_page);
    if (cow.is_ok && cow.is_copied) sync_slot_pages(ar.slot_id);
}

models::SlotSampling Loop::build_slot_sampling(const ActiveReq& ar, bool has_gumbel) const noexcept {
    const Sampling& s = ar.req->sampling;
    models::SlotSampling out{};
    out.params.temperature = s.temperature;
    out.params.top_k = s.top_k.value_or(0);
    out.params.top_p = s.top_p;
    out.params.min_p = s.min_p;
    out.penalties.presence = s.presence_penalty;
    out.penalties.frequency = s.frequency_penalty;
    out.penalties.repeat = s.repeat_penalty;
    out.rng_seed = ar.req->resolved_seed;
    out.rng_counter = ar.req->rng_counter;
    const std::size_t gen_n = ar.req->committed_gen.size();
    out.forced_token_id =
        gen_n < ar.req->forced_owned.size() ? ar.req->forced_owned[gen_n] : -1;
    out.logprobs_top_k = s.logprobs ? s.logprobs_top_k : 0;
    out.has_bitmask = (s.constraint != nullptr && s.constraint->is_active());
    out.has_modifiers = s.has_logit_modifiers();
    out.has_gumbel_coupling = has_gumbel && (s.temperature > 0.0f) && (out.forced_token_id < 0);
    return out;
}

bool Loop::ensure_pages_for_step(std::span<const KvStepReserveRequest> reqs,
                                 std::vector<KvStepAllocation>& out_allocs) {
    if (kv_pool_.try_reserve_step(reqs, out_allocs)) return true;
    const KvPoolStats ks = kv_pool_.stats();
    if (ks.mapped_pages < ks.reserved_max_pages) {
        int need = 0;
        for (const auto& r : reqs) need += std::max(0, r.extra_pages);
        const int want = std::min(
            ks.reserved_max_pages,
            ks.mapped_pages + std::max(need, kv_pool_.config().grow_step_pages));
        const int grown = runtime_.grow_kv_pages(want);
        if (grown > ks.mapped_pages) {
            kv_pool_.grow_mapped(grown);
            if (kv_pool_.try_reserve_step(reqs, out_allocs)) return true;
        }
    }
    return false;
}

void Loop::worker_main() noexcept {
    try {
        if (ops_.on_worker_start) ops_.on_worker_start();
    } catch (...) {
    }
    for (;;) {
        {
            std::unique_lock lock(mu_);
            cv_.wait(lock, [&] {
                return stopping_ || !waiting_.empty() || !control_cmds_.empty() || !active_.empty();
            });
            if (stopping_ && active_.empty()) {
                lock.unlock();
                if (store_ != nullptr && store_->stats().disk.has_value()) {
                    try {
                        (void)run_force_park_on_worker();
                    } catch (...) {
                    }
                }
                lock.lock();
                while (!waiting_.empty()) {
                    auto req = std::move(waiting_.front());
                    waiting_.pop_front();
                    waiting_count_.store(static_cast<int>(waiting_.size()), std::memory_order_release);
                    {
                        std::lock_guard dlk(req->done_mu);
                        req->stats.finish = FinishReason::cancelled;
                        req->done = true;
                    }
                    req->done_cv.notify_all();
                }
                while (!control_cmds_.empty()) {
                    auto cmd = std::move(control_cmds_.front());
                    control_cmds_.pop_front();
                    {
                        std::lock_guard clk(cmd->mu);
                        cmd->done = true;
                    }
                    cmd->cv.notify_all();
                }
                discard_pending_batch_draft();
                release_idle_slot0();
                try {
                    if (ops_.on_worker_stop) ops_.on_worker_stop();
                } catch (...) {
                }
                return;
            }
        }
        try {
            worker_tick();
        } catch (...) {
            if (ops_.drain_stream) ops_.drain_stream();
            const std::exception_ptr ep = std::current_exception();
            while (!active_.empty()) fail_active(active_.size() - 1, ep);
        }
    }
}

void Loop::handle_control_cmds() {
    std::shared_ptr<ControlCmd> cmd;
    {
        std::lock_guard lock(mu_);
        if (control_cmds_.empty() || !active_.empty()) return;
        cmd = std::move(control_cmds_.front());
        control_cmds_.pop_front();
    }
    try {
        if (ops_.drain_stream) ops_.drain_stream();
        if (cmd->kind == ControlCmd::Kind::force_park) {
            cmd->parked_count = run_force_park_on_worker();
        } else {
            if (tier::has_tier(cmd->mask, tier::TierMask::l1_vram)) {
                discard_pending_batch_draft();
                release_idle_slot0();
                kv_pool_.evict_cached_above(0);
                runtime_.reset_state();
                runtime_.clear_caches();
                if (drafter_ != nullptr) {
                    drafter_->reset(runtime_.stream());
                    drafter_->clear_caches();
                }
            }
            if (tier::has_tier(cmd->mask, tier::TierMask::l2_ram) ||
                tier::has_tier(cmd->mask, tier::TierMask::l3_disk)) {
                drain_bg_park();
                if (store_ != nullptr) store_->clear(cmd->mask);
                kv_pool_.clear_tier_entries();
                if (!(tier::has_tier(cmd->mask, tier::TierMask::l2_ram) &&
                      tier::has_tier(cmd->mask, tier::TierMask::l3_disk))) {
                    reload_tier_index();
                }
            }
        }
    } catch (...) {
        cmd->error = std::current_exception();
    }
    {
        std::lock_guard clk(cmd->mu);
        cmd->done = true;
    }
    cmd->cv.notify_all();
}

void Loop::try_admit_waiting() {
    for (;;) {
        struct ScoredCand {
            std::shared_ptr<Request> req;
            double score = 0.0;
            bool cancelled = false;
        };
        std::vector<ScoredCand> cands;
        {
            std::lock_guard lock(mu_);
            if (waiting_.empty() || stopping_) return;
            const std::size_t scan_lim = std::min<std::size_t>(waiting_.size(), 16);
            cands.reserve(scan_lim);
            const auto t_now = now();
            const bool use_lpm = (kv_pool_.config().isolation != tier::CacheIsolation::off);
            for (std::size_t i = 0; i < scan_lim; ++i) {
                const auto& w = waiting_[i];
                if (w->cancel.is_requested()) {
                    cands.push_back(ScoredCand{w, 1e9, true});
                    continue;
                }
                const int hit = use_lpm
                                    ? kv_pool_.peek_prefix_tokens(w->prompt_ids, w->image_digests,
                                                                  w->tenant_ns)
                                    : 0;
                const int unmatched = std::max(0, static_cast<int>(w->prompt_ids.size()) - hit);
                const double wait_s =
                    std::chrono::duration<double>(t_now - w->submitted_at).count();
                // LPM reuse + remaining-prefill SJF + linear anti-starvation aging + resumed boost
                const double sjf_bonus =
                    160.0 / (1.0 + static_cast<double>(unmatched) / 8192.0);
                const double score =
                    static_cast<double>(hit) / 1024.0 + sjf_bonus +
                    std::max(0.0, wait_s) * 8.0 + (w->is_resumed ? 1000.0 : 0.0);
                cands.push_back(ScoredCand{w, score, false});
            }
        }
        std::stable_sort(cands.begin(), cands.end(),
                         [](const ScoredCand& a, const ScoredCand& b) {
                             if (a.cancelled != b.cancelled) return a.cancelled;
                             return a.score > b.score;
                         });

        bool admitted_any = false;
        for (const ScoredCand& sc : cands) {
            if (sc.cancelled) {
                {
                    std::lock_guard lock(mu_);
                    auto it = std::find(waiting_.begin(), waiting_.end(), sc.req);
                    if (it != waiting_.end()) {
                        waiting_.erase(it);
                        waiting_count_.store(static_cast<int>(waiting_.size()),
                                             std::memory_order_release);
                    }
                }
                {
                    std::lock_guard dlk(sc.req->done_mu);
                    sc.req->stats.finish = FinishReason::cancelled;
                    sc.req->done = true;
                }
                sc.req->done_cv.notify_all();
                admitted_any = true;
                break;
            }
            if (admit_one(sc.req)) {
                {
                    std::lock_guard lock(mu_);
                    auto it = std::find(waiting_.begin(), waiting_.end(), sc.req);
                    if (it != waiting_.end()) {
                        waiting_.erase(it);
                        waiting_count_.store(static_cast<int>(waiting_.size()),
                                             std::memory_order_release);
                    }
                }
                admitted_any = true;
                break;
            }
            if (kv_pool_.stats().active_slots >= kv_pool_.config().max_slots) return;
        }
        if (!admitted_any) return;
    }
}

bool Loop::admit_one(std::shared_ptr<Request> req) {
    std::vector<int32_t> full_tokens = req->prompt_ids;
    if (!req->committed_gen.empty()) {
        full_tokens.insert(full_tokens.end(), req->committed_gen.begin(), req->committed_gen.end());
    }
    if (try_admit_idle_slot0(req, full_tokens)) return true;

    const int page_tokens = kv_pool_.config().page_tokens;
    KvMatchResult match = kv_pool_.match_prefix(full_tokens, req->image_digests, req->tenant_ns);
    const bool radix_tier_hit = match.page_ids.empty() && match.tier_store_id != 0;
    ReuseMode reuse = (!radix_tier_hit && match.reused_tokens > 0)
                          ? (match.checkpoint_slot >= 0 ? ReuseMode::checkpoint : ReuseMode::extend)
                          : ReuseMode::none;

    std::optional<tier::PrefixMatch> tier_hit;
    if (radix_tier_hit && store_ != nullptr && ops_.restore_pages != nullptr &&
        cfg_.cache_isolation != tier::CacheIsolation::off) {
        tier::Location loc =
            store_->kind() == tier::Kind::disk ? tier::Location::disk : tier::Location::host_ram;
        if (const auto meta = store_->meta(match.tier_store_id)) loc = meta->resident;
        tier_hit = tier::PrefixMatch{match.tier_store_id, match.reused_tokens, loc};
    } else if (store_ != nullptr && ops_.restore_pages != nullptr &&
               cfg_.cache_isolation != tier::CacheIsolation::off) {
        const uint64_t eff_tenant =
            cfg_.cache_isolation == tier::CacheIsolation::tenant ? req->tenant_ns : 0ULL;
        const int min_toks = std::max(cfg_.min_park_tokens, match.reused_tokens + 1);
        const auto fallback =
            store_->find_prefix(full_tokens, min_toks, eff_tenant, req->image_digests);
        if (fallback.has_value() &&
            fallback->matched_tokens < static_cast<int>(full_tokens.size())) {
            tier_hit = fallback;
        }
    }

    const int l1_reused = radix_tier_hit ? 0 : match.reused_tokens;
    if (tier_hit.has_value()) {
        int active_dec_cnt = 0;
        for (const auto& a : active_) {
            if (!a->is_prefilling) ++active_dec_cnt;
        }
        const bool is_disk = (tier_hit->resident == tier::Location::disk);
        const bool can_delta_restore = (ops_.restore_pages_delta != nullptr && l1_reused > 0 &&
                                        !match.page_ids.empty() &&
                                        tier_hit->matched_tokens > l1_reused);
        const plan::RestoreCostDecision rdec = plan::evaluate_parked_restore(plan::RestoreCostInput{
            .l1_reused_tokens = l1_reused,
            .tier_matched_tokens = tier_hit->matched_tokens,
            .page_tokens = page_tokens,
            .slot_state_bytes = batch_spec_.slot_state_bytes,
            .kv_page_bytes = batch_spec_.kv_page_bytes,
            .is_disk = is_disk,
            .restore_gb_s = is_disk ? measured_restore_disk_gb_s_ : measured_restore_ram_gb_s_,
            .prefill_tok_s = measured_prefill_tok_s_,
            .active_decode_slots = active_dec_cnt,
            .delta_restore_enabled = can_delta_restore,
        });
        if (!rdec.should_restore) {
            tier_hit.reset();
        }
    }
    const bool use_delta_restore =
        (tier_hit && ops_.restore_pages_delta != nullptr && l1_reused > 0 &&
         !match.page_ids.empty() && tier_hit->matched_tokens > l1_reused &&
         (l1_reused % page_tokens) == 0 &&
         static_cast<int>(match.page_ids.size()) == (l1_reused / page_tokens));
    const int l1_keep_pages = use_delta_restore ? static_cast<int>(match.page_ids.size()) : 0;
    const int target_reused = tier_hit ? tier_hit->matched_tokens : l1_reused;
    const int unmatched = static_cast<int>(full_tokens.size()) - target_reused;
    const int initial_extra_pages =
        tier_hit ? std::max(0, math::ceil_div(target_reused, page_tokens) - l1_keep_pages) : 1;

    KvPoolStats ks = kv_pool_.stats();
    if (!plan::can_admit(ks, page_tokens, unmatched)) {
        if (ks.active_slots < ks.max_slots && ks.mapped_pages < ks.reserved_max_pages) {
            const int need_pages = math::ceil_div(unmatched + 256, page_tokens);
            const int want = std::min(
                ks.reserved_max_pages,
                ks.mapped_pages + std::max(need_pages, kv_pool_.config().grow_step_pages));
            const int grown = runtime_.grow_kv_pages(want);
            if (grown > ks.mapped_pages) kv_pool_.grow_mapped(grown);
            ks = kv_pool_.stats();
        }
        if (!plan::can_admit(ks, page_tokens, unmatched)) return false;
    }

    std::array<bool, models::k_max_active_slots> occupied{};
    const int max_slots = kv_pool_.config().max_slots;
    for (int i = 0; i < max_slots; ++i) occupied[static_cast<std::size_t>(i)] = kv_pool_.is_slot_active(i);
    const int32_t pref_slot = plan::slot(
        max_slots, std::span<const bool>(occupied.data(), static_cast<std::size_t>(max_slots)));
    if (pref_slot < 0) return false;

    KvMatchResult admit_match = (tier_hit && !use_delta_restore) ? KvMatchResult{} : match;
    const int32_t slot_id =
        kv_pool_.admit_slot(req->id, admit_match, initial_extra_pages, req->tenant_ns, pref_slot);
    if (slot_id < 0) return false;
    invalidate_pending_batch_draft_slot(slot_id);

    int start_pos = l1_reused;
    tier::Location reuse_location = tier::Location::host_ram;
    if (tier_hit) {
        const std::vector<int32_t> restore_pids = kv_pool_.slot_pages(slot_id);
        const auto rt0 = now();
        const bool ok =
            use_delta_restore
                ? ops_.restore_pages_delta(tier_hit->id, restore_pids, l1_keep_pages,
                                           models::SlotRef{slot_id, models::SlotKind::active})
                : ops_.restore_pages(tier_hit->id, restore_pids,
                                     models::SlotRef{slot_id, models::SlotKind::active});
        if (ok) {
            const double dt_s = std::chrono::duration<double>(now() - rt0).count();
            if (dt_s > 1e-4) {
                const std::size_t copied_pages =
                    restore_pids.size() > static_cast<std::size_t>(l1_keep_pages)
                        ? (restore_pids.size() - static_cast<std::size_t>(l1_keep_pages))
                        : 0u;
                const std::size_t restored_bytes =
                    batch_spec_.slot_state_bytes + copied_pages * batch_spec_.kv_page_bytes;
                const double obs_gb_s =
                    std::clamp(static_cast<double>(restored_bytes) / (dt_s * 1e9), 0.25, 64.0);
                double& ema = (tier_hit->resident == tier::Location::disk)
                                  ? measured_restore_disk_gb_s_
                                  : measured_restore_ram_gb_s_;
                ema = 0.75 * ema + 0.25 * obs_gb_s;
            }
            start_pos = tier_hit->matched_tokens;
            reuse = ReuseMode::parked;
            reuse_location = tier_hit->resident;
        } else {
            kv_pool_.detach_tier_entry(tier_hit->id);
            if (use_delta_restore && match.checkpoint_slot >= 0) {
                kv_pool_.trim_tail_pages(slot_id, l1_keep_pages);
                runtime_.copy_slot(models::SlotRef{slot_id, models::SlotKind::active},
                                   models::SlotRef{match.checkpoint_slot, models::SlotKind::checkpoint});
                start_pos = l1_reused;
                reuse = ReuseMode::checkpoint;
            } else {
                kv_pool_.trim_tail_pages(slot_id, 0);
                std::vector<int32_t> fresh;
                (void)kv_pool_.reserve_slot_pages(slot_id, 1, fresh);
                start_pos = 0;
                reuse = ReuseMode::none;
                runtime_.reset_slot(slot_id);
            }
        }
    } else if (match.checkpoint_slot >= 0) {
        runtime_.copy_slot(models::SlotRef{slot_id, models::SlotKind::active},
                           models::SlotRef{match.checkpoint_slot, models::SlotKind::checkpoint});
    } else if (start_pos == 0) {
        runtime_.reset_slot(slot_id);
    }

    sync_slot_pages(slot_id);
    if (drafter_ != nullptr) drafter_->reset_slot(slot_id, runtime_.stream());

    const std::vector<int32_t> pen_hist =
        plan::resume_penalties(req->prompt_ids, req->committed_gen, req->sampling.repeat_last_n);
    runtime_.set_slot_modifiers(slot_id, req->sampling, pen_hist);

    auto ar = std::make_unique<ActiveReq>();
    ar->req = req;
    ar->slot_id = slot_id;
    ar->all_tokens = std::move(full_tokens);
    ar->target_prefill_tokens = static_cast<int>(ar->all_tokens.size());
    ar->prefill_pos = start_pos;
    ar->seq_tokens = start_pos;
    ar->kv_synced_tokens = start_pos;
    ar->is_prefilling = true;

    if (!req->billing_frozen) {
        req->stats.reused_tokens = std::clamp(start_pos, 0, std::max(0, req->stats.prompt_tokens));
        req->stats.reuse = reuse;
        req->stats.reuse_location = reuse_location;
        req->billing_frozen = true;
    }

    if (drafter_ != nullptr && start_pos > 0) {
        drafter_->observe_slot(
            slot_id, 0,
            std::span<const int32_t>(ar->all_tokens.data(), static_cast<std::size_t>(start_pos)),
            nullptr, runtime_.stream());
        ar->suffix_synced_pos = start_pos;
    }

    active_.push_back(std::move(ar));
    active_request_count_.store(static_cast<int>(active_.size()), std::memory_order_relaxed);
    return true;
}

Loop::SplitPlan Loop::plan_prefill_split(const ActiveReq& active_req,
                                           int max_chunk_tokens) const noexcept {
    const int remaining_tokens =
        std::max(0, active_req.target_prefill_tokens - active_req.prefill_pos);
    int chunk = std::max(0, max_chunk_tokens);
    int split_to_save = 0;
    bool split_is_intermediate = true;
    int next_split_idx = active_req.next_checkpoint_split_idx;
    const int page_tokens = kv_pool_.config().page_tokens;
    const auto splits_any_image = [&](int pos) noexcept -> bool {
        for (const PromptImage& img : active_req.req->images) {
            const int end_i = img.token_pos + image_tokens_for(img, runtime_.vision_tile_px());
            if (img.token_pos < pos && pos < end_i) return true;
        }
        return false;
    };
    constexpr int k_min_implicit_checkpoint_tokens = 64;
    const int min_ckpt_tokens =
        (active_req.req->max_new_tokens == 0)
            ? page_tokens
            : std::max(page_tokens, k_min_implicit_checkpoint_tokens);
    while (next_split_idx < active_req.req->checkpoint_split_count) {
        const int raw_split =
            active_req.req->checkpoint_splits[static_cast<std::size_t>(next_split_idx)];
        const int aligned_split = (raw_split / page_tokens) * page_tokens;
        if (aligned_split < min_ckpt_tokens || aligned_split <= active_req.prefill_pos ||
            aligned_split >= active_req.target_prefill_tokens) {
            ++next_split_idx;
            continue;
        }
        if (splits_any_image(aligned_split)) {
            ++next_split_idx;
            continue;
        }
        if (aligned_split < active_req.prefill_pos + chunk) {
            chunk = aligned_split - active_req.prefill_pos;
            split_to_save = aligned_split;
            ++next_split_idx;
        } else if (aligned_split == active_req.prefill_pos + chunk) {
            split_to_save = aligned_split;
            ++next_split_idx;
        }
        break;
    }
    if (split_to_save == 0 && !active_req.req->prefill_notified &&
        batch_spec_.branch_mode == models::BranchMode::checkpointed &&
        batch_spec_.checkpoint_slots > 0) {
        const int aligned_end = (active_req.target_prefill_tokens / page_tokens) * page_tokens;
        const bool worth_implicit_split =
            (aligned_end >= min_ckpt_tokens) &&
            ((aligned_end == active_req.target_prefill_tokens) || (aligned_end >= 512));
        if (worth_implicit_split && aligned_end > active_req.prefill_pos &&
            aligned_end > active_req.highest_saved_split && !splits_any_image(aligned_end)) {
            const int end_next = active_req.prefill_pos + std::min(chunk, remaining_tokens);
            if (aligned_end <= end_next) {
                if (aligned_end < end_next) chunk = aligned_end - active_req.prefill_pos;
                split_to_save = aligned_end;
                split_is_intermediate = false;
            }
        }
    }
    const int eff_chunk = std::min(chunk, remaining_tokens);
    const int next_pos = active_req.prefill_pos + eff_chunk;
    return SplitPlan{
        .chunk = eff_chunk,
        .next_pos = next_pos,
        .split_to_save = split_to_save,
        .next_split_idx = next_split_idx,
        .split_is_intermediate = split_is_intermediate,
        .is_final = (next_pos >= active_req.target_prefill_tokens),
    };
}

void Loop::finish_prefill_slot(ActiveReq& active_req, const SplitPlan& split,
                               const models::PrefillResult& result, bool allow_solo_spec) {
    if (result.cancelled || active_req.req->cancel.is_requested()) {
        for (std::size_t i = 0; i < active_.size(); ++i) {
            if (active_[i].get() == &active_req) {
                finish_active(i, FinishReason::cancelled, false);
                return;
            }
        }
        return;
    }

    if (drafter_ != nullptr && split.chunk > 0) {
        const draft::SlotCaps dcaps = drafter_->slot_caps();
        if (active_req.slot_id < dcaps.max_suffix_slots) {
            active_req.suffix_synced_pos = split.next_pos;
        }
        if (active_req.slot_id < dcaps.max_neural_slots) {
            active_req.neural_synced_pos = split.next_pos;
        }
    }

    active_req.prefill_pos = split.next_pos;
    active_req.seq_tokens = split.next_pos;
    active_req.kv_synced_tokens = split.next_pos;
    used_ctx_tokens_.store(split.next_pos, std::memory_order_relaxed);
    seal_and_sync(active_req);
    if (active_req.req->on_prefill_progress) {
        const int total_to_prefill =
            std::max(0, active_req.target_prefill_tokens - active_req.req->stats.reused_tokens);
        const int done_prefill =
            std::clamp(split.next_pos - active_req.req->stats.reused_tokens, 0, total_to_prefill);
        active_req.req->on_prefill_progress(done_prefill, total_to_prefill);
    }

    if (split.split_to_save > 0 && batch_spec_.checkpoint_slots > 0) {
        const std::span<const int32_t> split_prefix(
            active_req.all_tokens.data(), static_cast<std::size_t>(split.split_to_save));
        const auto ck = kv_pool_.attach_checkpoint(
            active_req.slot_id, split_prefix, active_req.req->image_digests,
            split.split_is_intermediate);
        if (ck.evicted.has_value()) {
            const uint64_t eff_tenant =
                cfg_.cache_isolation == tier::CacheIsolation::tenant ? active_req.req->tenant_ns
                                                                     : 0ULL;
            const bool superseded_by_new =
                ck.evicted->tenant_ns == eff_tenant &&
                ck.evicted->tokens.size() <= split_prefix.size() &&
                std::equal(ck.evicted->tokens.begin(), ck.evicted->tokens.end(),
                           split_prefix.begin()) &&
                ck.evicted->image_digests.size() <= active_req.req->image_digests.size() &&
                std::equal(ck.evicted->image_digests.begin(), ck.evicted->image_digests.end(),
                           active_req.req->image_digests.begin());
            if (!superseded_by_new) park_evicted_checkpoint(*ck.evicted);
        }
        if (ck.checkpoint_slot >= 0) {
            runtime_.copy_slot(models::SlotRef{ck.checkpoint_slot, models::SlotKind::checkpoint},
                               models::SlotRef{active_req.slot_id, models::SlotKind::active});
            active_req.highest_saved_split =
                std::max(active_req.highest_saved_split, split.split_to_save);
        }
    }

    if (!split.is_final) return;

    active_req.first_logits_dev = result.last_logits_dev;
    active_req.is_prefilling = false;
    if (!active_req.req->prefill_notified) {
        const int created =
            active_req.highest_saved_split > active_req.req->stats.reused_tokens
                ? (active_req.highest_saved_split - active_req.req->stats.reused_tokens)
                : 0;
        active_req.req->stats.cache_created_tokens = created;
        active_req.req->prefill_notified = true;
        if (active_req.req->on_prefill) {
            active_req.req->on_prefill(active_req.req->stats.reused_tokens, created);
        }
    }

    int remaining_gen =
        active_req.req->max_new_tokens - static_cast<int>(active_req.req->committed_gen.size());
    if (!active_req.req->forced_owned.empty()) {
        const int remaining_forced =
            static_cast<int>(active_req.req->forced_owned.size()) -
            static_cast<int>(active_req.req->committed_gen.size());
        remaining_gen = std::min(remaining_gen, remaining_forced);
    }
    const int remaining_ctx = runtime_.max_ctx_tokens() - active_req.seq_tokens;
    if (remaining_gen > remaining_ctx) {
        active_req.hit_ctx_cap = true;
        remaining_gen = std::max(0, remaining_ctx);
    }

    if (remaining_gen <= 0) {
        for (std::size_t i = 0; i < active_.size(); ++i) {
            if (active_[i].get() == &active_req) {
                finish_active(i,
                              active_req.hit_ctx_cap ? FinishReason::ctx_limit
                                                     : FinishReason::length,
                              true);
                return;
            }
        }
        return;
    }

    if (allow_solo_spec && active_.size() == 1 && active_req.slot_id == 0 && drafter_ != nullptr &&
        !active_req.req->sampling.logprobs &&
        (runtime_.supports_paged_solo_spec() || is_identity_pages(kv_pool_.slot_pages(0)))) {
        bool has_waiting = false;
        {
            std::lock_guard lock(mu_);
            has_waiting = !waiting_.empty();
        }
        if (!has_waiting && remaining_gen > 1 && active_req.first_logits_dev != nullptr &&
            step_solo_spec(active_req)) {
            return;
        }
    }

    const int words = kernels::head::bitmask_words(runtime_.vocab_size());
    const int stride = kernels::head::bitmask_stride_words(runtime_.vocab_size());
    std::vector<uint32_t> bm_host;
    const uint32_t* bm_ptr = nullptr;
    if (active_req.req->sampling.constraint != nullptr &&
        active_req.req->sampling.constraint->is_active() && words > 0) {
        bm_host.assign(static_cast<std::size_t>(stride), 0xFFFFFFFFu);
        if (active_req.req->sampling.constraint->fill_bitmask(bm_host.data(), words)) {
            bm_ptr = bm_host.data();
        }
    }

    const models::SlotSampling sampling = build_slot_sampling(active_req, false);
    const models::SlotSampleResult sample =
        runtime_.sample_slot_logits(active_req.slot_id, sampling, bm_ptr, bm_ptr ? stride : 0);
    if (sample.error == models::SlotError::invalid_logits) {
        for (std::size_t i = 0; i < active_.size(); ++i) {
            if (active_[i].get() == &active_req) {
                fail_active(i, std::make_exception_ptr(
                                   std::runtime_error("invalid_logits during prefill sample")));
                return;
            }
        }
        return;
    }

    ++active_req.req->rng_counter;
    FinishReason reason = FinishReason::stop;
    std::array<int32_t, 1> tok_arr{sample.token_id};
    std::array<TokenLogprob, 1> lp_arr{};
    std::span<const TokenLogprob> lp_span{};
    if (sample.logprob.has_value()) {
        lp_arr[0] = *sample.logprob;
        lp_span = std::span<const TokenLogprob>(lp_arr.data(), 1);
    }
    const int pre_sample_seq = active_req.seq_tokens;
    const bool keep_going = commit_tokens(active_req, tok_arr, lp_span, reason);
    if (keep_going && drafter_ != nullptr && active_req.seq_tokens > pre_sample_seq) {
        if (active_req.neural_synced_pos == pre_sample_seq) {
            active_req.neural_synced_pos = active_req.seq_tokens;
        }
        const draft::SlotCaps dcaps = drafter_->slot_caps();
        if (active_req.slot_id < dcaps.max_suffix_slots) {
            drafter_->observe_slot(active_req.slot_id, pre_sample_seq, tok_arr, nullptr,
                                   runtime_.stream());
            active_req.suffix_synced_pos = active_req.seq_tokens;
        }
    }
    if (!keep_going) {
        for (std::size_t i = 0; i < active_.size(); ++i) {
            if (active_[i].get() == &active_req) {
                finish_active(i, reason, true);
                return;
            }
        }
    }
}

void Loop::step_prefill(ActiveReq& ar) {
    if (ar.req->cancel.is_requested()) {
        for (std::size_t i = 0; i < active_.size(); ++i) {
            if (active_[i].get() == &ar) {
                finish_active(i, FinishReason::cancelled, false);
                return;
            }
        }
        return;
    }

    int decode_slots = 0;
    for (const auto& a : active_) {
        if (!a->is_prefilling) ++decode_slots;
    }

    const int max_chunk = plan::chunk_tokens(plan::ChunkInput{
        .start_pos = ar.prefill_pos,
        .prompt_tokens = ar.target_prefill_tokens,
        .prefill_chunk_tokens = cfg_.prefill_chunk_tokens,
        .active_decode_slots = decode_slots,
        .itl_target_ms = cfg_.itl_target_ms,
        .measured_prefill_tok_s = measured_prefill_tok_s_,
        .measured_decode_ms = measured_decode_ms_,
        .vision_tile_px = runtime_.vision_tile_px(),
        .images = ar.req->images,
    });
    const SplitPlan split = plan_prefill_split(ar, max_chunk);

    const int page_tokens = kv_pool_.config().page_tokens;
    const int need_pages = math::ceil_div(split.next_pos, page_tokens);
    const int cur_pages = static_cast<int>(kv_pool_.slot_pages(ar.slot_id).size());
    if (need_pages > cur_pages) {
        const KvStepReserveRequest rreq{ar.slot_id, need_pages - cur_pages};
        std::vector<KvStepAllocation> allocs;
        if (!ensure_pages_for_step(std::span<const KvStepReserveRequest>(&rreq, 1), allocs)) {
            if (active_.size() == 1) {
                finish_active(0, FinishReason::ctx_limit, false);
                return;
            }
            preempt_one_victim();
            return;
        }
        sync_slot_pages(ar.slot_id);
    }
    ar.next_checkpoint_split_idx = split.next_split_idx;
    if (ar.prefill_pos > 0) ensure_sealkv_private_page(ar);

    const std::vector<int32_t> pages = kv_pool_.slot_pages(ar.slot_id);
    const std::span<const int32_t> tok_span(ar.all_tokens.data() + ar.prefill_pos,
                                            static_cast<std::size_t>(split.chunk));

    std::vector<PromptImage> chunk_imgs;
    for (const PromptImage& img : ar.req->images) {
        const int end_i = img.token_pos + image_tokens_for(img, runtime_.vision_tile_px());
        if (img.token_pos >= ar.prefill_pos && end_i <= split.next_pos) chunk_imgs.push_back(img);
    }

    const auto t0 = now();
    const models::PrefillResult pre = runtime_.prefill(
        models::PrefillRequest{
            .tokens = tok_span,
            .images = chunk_imgs,
            .start_pos = ar.prefill_pos,
            .record_taps = (drafter_ != nullptr && drafter_->has_taps()),
            .cancel = ar.req->cancel,
            .slot_id = ar.slot_id,
            .page_ids = pages,
            .total_seq_tokens = split.next_pos,
            .wants_logits = split.is_final,
        },
        drafter_);
    const double dt_s = std::chrono::duration<double>(now() - t0).count();
    if (dt_s > 0.0 && pre.processed_tokens > 0) {
        measured_prefill_tok_s_ = static_cast<double>(pre.processed_tokens) / dt_s;
    }

    finish_prefill_slot(ar, split, pre, true);
}

void Loop::step_prefill_batch(std::size_t leader_idx, int decode_count) {
    ActiveReq* leader = active_[leader_idx].get();
    for (std::size_t i = active_.size(); i-- > 0;) {
        if (active_[i]->is_prefilling && active_[i]->req->cancel.is_requested()) {
            if (active_[i].get() == leader) leader = nullptr;
            finish_active(i, FinishReason::cancelled, false);
        }
    }
    if (leader == nullptr) {
        for (const auto& entry : active_) {
            if (entry->is_prefilling) {
                leader = entry.get();
                break;
            }
        }
        if (leader == nullptr) return;
    }
    if (!leader->req->images.empty()) {
        step_prefill(*leader);
        return;
    }

    std::vector<ActiveReq*> candidates;
    candidates.reserve(active_.size());
    candidates.push_back(leader);
    std::vector<ActiveReq*> others;
    others.reserve(active_.size());
    for (const auto& entry : active_) {
        if (entry.get() != leader && entry->is_prefilling && entry->req->images.empty()) {
            others.push_back(entry.get());
        }
    }
    std::stable_sort(others.begin(), others.end(), [](const ActiveReq* lhs, const ActiveReq* rhs) {
        return (lhs->target_prefill_tokens - lhs->prefill_pos) <
               (rhs->target_prefill_tokens - rhs->prefill_pos);
    });
    candidates.insert(candidates.end(), others.begin(), others.end());
    if (candidates.size() < 2) {
        step_prefill(*candidates[0]);
        return;
    }

    int total_remaining_tokens = 0;
    for (const ActiveReq* active_req : candidates) {
        total_remaining_tokens += std::max(0, active_req->target_prefill_tokens - active_req->prefill_pos);
    }
    int budget_tokens = std::min(
        plan::chunk_tokens(plan::ChunkInput{
            .start_pos = 0,
            .prompt_tokens = total_remaining_tokens,
            .prefill_chunk_tokens = cfg_.prefill_chunk_tokens,
            .active_decode_slots = decode_count,
            .itl_target_ms = cfg_.itl_target_ms,
            .measured_prefill_tok_s = measured_prefill_tok_s_,
            // Decode is piggybacked INSIDE this single mixed forward pass (~2ms marginal cost),
            // not executed serially after prefill — do not over-shrink prefill chunks!
            .measured_decode_ms = 2.0,
            .vision_tile_px = runtime_.vision_tile_px(),
        }),
        batch_spec_.packed_prefill_cap_tokens);

    struct PackedItem {
        ActiveReq* active_req = nullptr;
        SplitPlan split{};
        int extra_pages = 0;
        std::vector<int32_t> pages;
    };
    const int page_tokens = kv_pool_.config().page_tokens;
    std::vector<PackedItem> packed;
    packed.reserve(candidates.size());
    for (ActiveReq* active_req : candidates) {
        if (budget_tokens <= 0) break;
        const int remaining = active_req->target_prefill_tokens - active_req->prefill_pos;
        if (remaining <= 0) continue;
        const SplitPlan split = plan_prefill_split(*active_req, std::min(remaining, budget_tokens));
        if (split.chunk <= 0) continue;
        const int need_pages = math::ceil_div(split.next_pos, page_tokens);
        const int cur_pages = static_cast<int>(kv_pool_.slot_pages(active_req->slot_id).size());
        const int extra_pages = std::max(0, need_pages - cur_pages);
        packed.push_back(PackedItem{active_req, split, extra_pages, {}});
        budget_tokens -= split.chunk;
    }
    if (packed.size() < 2) {
        step_prefill(*candidates[0]);
        return;
    }

    std::vector<KvStepReserveRequest> reserve_reqs;
    reserve_reqs.reserve(packed.size());
    for (const PackedItem& item : packed) {
        if (item.extra_pages > 0) {
            reserve_reqs.push_back(KvStepReserveRequest{item.active_req->slot_id, item.extra_pages});
        }
    }
    if (!reserve_reqs.empty()) {
        std::vector<KvStepAllocation> allocs;
        if (!ensure_pages_for_step(reserve_reqs, allocs)) {
            step_prefill(*candidates[0]);
            return;
        }
    }
    for (PackedItem& item : packed) {
        item.active_req->next_checkpoint_split_idx = item.split.next_split_idx;
        if (item.extra_pages > 0) sync_slot_pages(item.active_req->slot_id);
        if (item.active_req->prefill_pos > 0) ensure_sealkv_private_page(*item.active_req);
        item.pages = kv_pool_.slot_pages(item.active_req->slot_id);
    }

    const bool record_taps = (drafter_ != nullptr && drafter_->has_taps());
    std::vector<models::PrefillRequest> reqs;
    reqs.reserve(packed.size());
    for (const PackedItem& item : packed) {
        reqs.push_back(models::PrefillRequest{
            .tokens = std::span<const int32_t>(
                item.active_req->all_tokens.data() + item.active_req->prefill_pos,
                static_cast<std::size_t>(item.split.chunk)),
            .images = {},
            .start_pos = item.active_req->prefill_pos,
            .record_taps = record_taps,
            .cancel = item.active_req->req->cancel,
            .slot_id = item.active_req->slot_id,
            .page_ids = item.pages,
            .total_seq_tokens = item.split.next_pos,
            .wants_logits = item.split.is_final,
        });
    }

    const auto t0 = now();
    const std::vector<models::PrefillResult> results = runtime_.prefill_batch(reqs, drafter_);
    const double dt_s = std::chrono::duration<double>(now() - t0).count();
    SEPPIA_CHECK(results.size() == packed.size(),
                 "engine::Loop::step_prefill_batch: result count mismatch");
    int total_processed = 0;
    for (const models::PrefillResult& res : results) total_processed += res.processed_tokens;
    if (dt_s > 0.0 && total_processed > 0) {
        measured_prefill_tok_s_ = static_cast<double>(total_processed) / dt_s;
    }

    for (std::size_t i = 0; i < packed.size(); ++i) {
        finish_prefill_slot(*packed[i].active_req, packed[i].split, results[i], false);
    }
}

void Loop::step_mixed_batch(std::size_t leader_idx) {
    discard_pending_batch_draft();
    ActiveReq* leader = (leader_idx < active_.size()) ? active_[leader_idx].get() : nullptr;
    for (std::size_t i = active_.size(); i-- > 0;) {
        if (active_[i]->req->cancel.is_requested()) {
            if (active_[i].get() == leader) leader = nullptr;
            finish_active(i, FinishReason::cancelled, !active_[i]->is_prefilling);
        }
    }
    if (leader == nullptr) {
        for (const auto& entry : active_) {
            if (entry->is_prefilling) {
                leader = entry.get();
                break;
            }
        }
        if (leader == nullptr) return;
    }
    if (!leader->req->images.empty()) {
        step_prefill(*leader);
        return;
    }

    std::vector<ActiveReq*> prefill_cands;
    prefill_cands.reserve(active_.size());
    prefill_cands.push_back(leader);
    std::vector<ActiveReq*> other_prefills;
    std::vector<ActiveReq*> decode_cands;
    other_prefills.reserve(active_.size());
    decode_cands.reserve(active_.size());
    for (const auto& entry : active_) {
        if (entry.get() == leader) continue;
        if (entry->is_prefilling) {
            if (entry->req->images.empty()) other_prefills.push_back(entry.get());
        } else if (!entry->all_tokens.empty() && entry->req->forced_owned.empty() &&
                   entry->slot_id >= 0 && entry->slot_id < batch_spec_.max_slots) {
            decode_cands.push_back(entry.get());
        }
    }
    if (decode_cands.empty()) {
        if (other_prefills.empty()) step_prefill(*leader);
        else step_prefill_batch(leader_idx, 0);
        return;
    }
    std::stable_sort(other_prefills.begin(), other_prefills.end(),
                     [](const ActiveReq* lhs, const ActiveReq* rhs) {
                         return (lhs->target_prefill_tokens - lhs->prefill_pos) <
                                (rhs->target_prefill_tokens - rhs->prefill_pos);
                     });
    prefill_cands.insert(prefill_cands.end(), other_prefills.begin(), other_prefills.end());

    const int decode_count = static_cast<int>(decode_cands.size());
    const int cap_for_prefill =
        std::max(1, batch_spec_.packed_prefill_cap_tokens - decode_count);
    int total_remaining_tokens = 0;
    for (const ActiveReq* ar : prefill_cands) {
        total_remaining_tokens += std::max(0, ar->target_prefill_tokens - ar->prefill_pos);
    }
    int budget_tokens = std::min(
        plan::chunk_tokens(plan::ChunkInput{
            .start_pos = 0,
            .prompt_tokens = total_remaining_tokens,
            .prefill_chunk_tokens = cfg_.prefill_chunk_tokens,
            .active_decode_slots = decode_count,
            .itl_target_ms = cfg_.itl_target_ms,
            .measured_prefill_tok_s = measured_prefill_tok_s_,
            // Decode is piggybacked INSIDE this single mixed forward pass (~2ms marginal cost),
            // not executed serially after prefill — do not over-shrink prefill chunks!
            .measured_decode_ms = 2.0,
            .vision_tile_px = runtime_.vision_tile_px(),
        }),
        cap_for_prefill);

    struct PackedPrefillItem {
        ActiveReq* active_req = nullptr;
        SplitPlan split{};
        int extra_pages = 0;
        std::vector<int32_t> pages;
    };
    struct PackedDecodeItem {
        ActiveReq* active_req = nullptr;
        int start_pos = 0;
        int extra_pages = 0;
        bool record_taps = false;
        std::vector<int32_t> pages;
    };

    const int page_tokens = kv_pool_.config().page_tokens;
    std::vector<PackedPrefillItem> packed_prefill;
    packed_prefill.reserve(prefill_cands.size());
    for (ActiveReq* ar : prefill_cands) {
        if (budget_tokens <= 0) break;
        const int remaining = ar->target_prefill_tokens - ar->prefill_pos;
        if (remaining <= 0) continue;
        const SplitPlan split = plan_prefill_split(*ar, std::min(remaining, budget_tokens));
        if (split.chunk <= 0) continue;
        const int need_pages = math::ceil_div(split.next_pos, page_tokens);
        const int cur_pages = static_cast<int>(kv_pool_.slot_pages(ar->slot_id).size());
        packed_prefill.push_back(
            PackedPrefillItem{ar, split, std::max(0, need_pages - cur_pages), {}});
        budget_tokens -= split.chunk;
    }
    if (packed_prefill.empty()) {
        step_prefill(*leader);
        return;
    }

    const draft::SlotCaps dcaps = drafter_ ? drafter_->slot_caps() : draft::SlotCaps{};
    const int max_neural_slots =
        std::min(batch_spec_.max_neural_spec_slots, dcaps.max_neural_slots);
    const int max_suffix_slots =
        std::min(batch_spec_.max_suffix_spec_slots, dcaps.max_suffix_slots);
    const bool drafter_has_taps = (drafter_ != nullptr && drafter_->has_taps());

    std::vector<PackedDecodeItem> packed_decode;
    packed_decode.reserve(decode_cands.size());
    for (ActiveReq* ar : decode_cands) {
        const int start_pos = std::max(0, ar->seq_tokens - 1);
        const int need_pages = math::ceil_div(start_pos + 1, page_tokens);
        const int cur_pages = static_cast<int>(kv_pool_.slot_pages(ar->slot_id).size());
        const bool rec_taps = drafter_has_taps && ar->slot_id < max_neural_slots;
        packed_decode.push_back(
            PackedDecodeItem{ar, start_pos, std::max(0, need_pages - cur_pages), rec_taps, {}});
    }

    std::vector<KvStepReserveRequest> reserve_reqs;
    reserve_reqs.reserve(packed_prefill.size() + packed_decode.size());
    for (const PackedPrefillItem& item : packed_prefill) {
        if (item.extra_pages > 0) {
            reserve_reqs.push_back(KvStepReserveRequest{item.active_req->slot_id, item.extra_pages});
        }
    }
    for (const PackedDecodeItem& item : packed_decode) {
        if (item.extra_pages > 0) {
            reserve_reqs.push_back(KvStepReserveRequest{item.active_req->slot_id, item.extra_pages});
        }
    }
    if (!reserve_reqs.empty()) {
        std::vector<KvStepAllocation> allocs;
        if (!ensure_pages_for_step(reserve_reqs, allocs)) {
            step_prefill(*leader);
            return;
        }
    }

    for (PackedPrefillItem& item : packed_prefill) {
        item.active_req->next_checkpoint_split_idx = item.split.next_split_idx;
        if (item.extra_pages > 0) sync_slot_pages(item.active_req->slot_id);
        if (item.active_req->prefill_pos > 0) ensure_sealkv_private_page(*item.active_req);
        item.pages = kv_pool_.slot_pages(item.active_req->slot_id);
    }
    for (PackedDecodeItem& item : packed_decode) {
        if (item.extra_pages > 0) sync_slot_pages(item.active_req->slot_id);
        ensure_sealkv_private_page(*item.active_req);
        item.pages = kv_pool_.slot_pages(item.active_req->slot_id);
    }

    std::vector<models::PrefillRequest> reqs;
    reqs.reserve(packed_prefill.size() + packed_decode.size());
    for (const PackedPrefillItem& item : packed_prefill) {
        reqs.push_back(models::PrefillRequest{
            .tokens = std::span<const int32_t>(
                item.active_req->all_tokens.data() + item.active_req->prefill_pos,
                static_cast<std::size_t>(item.split.chunk)),
            .images = {},
            .start_pos = item.active_req->prefill_pos,
            .record_taps = drafter_has_taps,
            .cancel = item.active_req->req->cancel,
            .slot_id = item.active_req->slot_id,
            .page_ids = item.pages,
            .total_seq_tokens = item.split.next_pos,
            .wants_logits = item.split.is_final,
            .is_decode = false,
        });
    }
    for (const PackedDecodeItem& item : packed_decode) {
        reqs.push_back(models::PrefillRequest{
            .tokens = std::span<const int32_t>(&item.active_req->all_tokens.back(), 1),
            .images = {},
            .start_pos = item.start_pos,
            .record_taps = item.record_taps,
            .cancel = item.active_req->req->cancel,
            .slot_id = item.active_req->slot_id,
            .page_ids = item.pages,
            .total_seq_tokens = item.start_pos + 1,
            .wants_logits = true,
            .is_decode = true,
        });
    }

    const auto t0 = now();
    const std::vector<models::PrefillResult> results = runtime_.prefill_batch(reqs, drafter_);
    const double dt_s = std::chrono::duration<double>(now() - t0).count();
    SEPPIA_CHECK(results.size() == reqs.size(),
                 "engine::Loop::step_mixed_batch: result count mismatch");
    int prefill_processed = 0;
    for (std::size_t i = 0; i < packed_prefill.size(); ++i) {
        prefill_processed += results[i].processed_tokens;
    }
    if (dt_s > 0.0 && prefill_processed > 0) {
        measured_prefill_tok_s_ = static_cast<double>(prefill_processed) / dt_s;
    }

    // Batched 1-sync sampling for all piggybacked decode slots directly out of dev_batch_logits.
    const int n_dec = static_cast<int>(packed_decode.size());
    std::array<models::SlotInput, models::k_max_active_slots> dec_inputs{};
    std::array<models::SlotSampling, models::k_max_active_slots> dec_sampling{};
    const int bitmask_words = kernels::head::bitmask_words(runtime_.vocab_size());
    const int bitmask_stride_words = kernels::head::bitmask_stride_words(runtime_.vocab_size());
    bool any_bitmask = false;
    int max_row_idx = 0;
    for (int di = 0; di < n_dec; ++di) {
        const auto uidx = static_cast<std::size_t>(di);
        ActiveReq& ar = *packed_decode[uidx].active_req;
        dec_inputs[uidx] = models::SlotInput{
            .slot_id = ar.slot_id,
            .token_id = ar.all_tokens.back(),
            .seq_tokens = packed_decode[uidx].start_pos,
            .new_page_id = -1,
            .new_logical_page = -1,
            .draft_tokens = 0,
            .offset_rows = ar.slot_id,
        };
        max_row_idx = std::max(max_row_idx, ar.slot_id);
        models::SlotSampling scfg = build_slot_sampling(ar, false);
        if (scfg.has_bitmask && ar.req->sampling.constraint != nullptr &&
            ar.req->sampling.constraint->is_active() && bitmask_words > 0) {
            if (!any_bitmask) {
                const std::size_t req_w =
                    static_cast<std::size_t>(n_dec) * static_cast<std::size_t>(bitmask_stride_words);
                if (packed_grammar_bitmasks_.size() < req_w) {
                    packed_grammar_bitmasks_.resize(req_w, 0xFFFFFFFFu);
                }
                std::fill_n(packed_grammar_bitmasks_.data(), req_w, 0xFFFFFFFFu);
                any_bitmask = true;
            }
            uint32_t* dst_bm =
                packed_grammar_bitmasks_.data() +
                uidx * static_cast<std::size_t>(bitmask_stride_words);
            if (!ar.req->sampling.constraint->fill_bitmask(dst_bm, bitmask_words)) {
                scfg.has_bitmask = false;
            }
        } else {
            scfg.has_bitmask = false;
        }
        dec_sampling[uidx] = scfg;
    }

    const models::BatchResult dec_batch_res = runtime_.sample_batch_logits(models::BatchRequest{
        .bucket_slots = n_dec,
        .verify_bucket_rows = 0,
        .active_slots = n_dec,
        .total_rows = max_row_idx + 1,
        .slots = std::span<const models::SlotInput>(dec_inputs.data(),
                                                    static_cast<std::size_t>(n_dec)),
        .sampling = std::span<const models::SlotSampling>(dec_sampling.data(),
                                                          static_cast<std::size_t>(n_dec)),
        .bitmasks_host = any_bitmask ? packed_grammar_bitmasks_.data() : nullptr,
        .bitmask_stride_words = any_bitmask ? bitmask_stride_words : 0,
        .record_taps = false,
        .allow_graph = false,
    });
    const bool have_batched_sample =
        static_cast<int>(dec_batch_res.slot_errors.size()) >= n_dec &&
        static_cast<int>(dec_batch_res.sampled_tokens.size()) > max_row_idx;

    for (std::size_t i = 0; i < packed_prefill.size(); ++i) {
        finish_prefill_slot(*packed_prefill[i].active_req, packed_prefill[i].split, results[i],
                            false);
    }

    for (int di = 0; di < n_dec; ++di) {
        const auto uidx = static_cast<std::size_t>(di);
        ActiveReq& ar = *packed_decode[uidx].active_req;
        models::SlotSampleResult sres{};
        if (have_batched_sample) {
            sres.error = dec_batch_res.slot_errors[uidx];
            sres.token_id = dec_batch_res.sampled_tokens[static_cast<std::size_t>(ar.slot_id)];
            if (uidx < dec_batch_res.logprobs.size() && dec_sampling[uidx].logprobs_top_k > 0) {
                sres.logprob = dec_batch_res.logprobs[uidx];
            }
        } else {
            const uint32_t* bm_ptr =
                (any_bitmask && dec_sampling[uidx].has_bitmask)
                    ? (packed_grammar_bitmasks_.data() +
                       uidx * static_cast<std::size_t>(bitmask_stride_words))
                    : nullptr;
            sres = runtime_.sample_slot_logits(ar.slot_id, dec_sampling[uidx], bm_ptr,
                                               bm_ptr ? bitmask_stride_words : 0);
        }

        if (sres.error == models::SlotError::invalid_logits) {
            for (std::size_t i = 0; i < active_.size(); ++i) {
                if (active_[i].get() == &ar) {
                    fail_active(i, std::make_exception_ptr(
                                       std::runtime_error("invalid_logits during mixed decode")));
                    break;
                }
            }
            continue;
        }

        ++ar.req->rng_counter;
        FinishReason reason = FinishReason::stop;
        std::array<int32_t, 1> tok_arr{sres.token_id};
        std::array<TokenLogprob, 1> lp_arr{};
        std::span<const TokenLogprob> lp_span{};
        if (sres.logprob.has_value()) {
            lp_arr[0] = *sres.logprob;
            lp_span = std::span<const TokenLogprob>(lp_arr.data(), 1);
        }
        const int pre_sample_seq = ar.seq_tokens;
        const bool keep_going = commit_tokens(ar, tok_arr, lp_span, reason);
        ar.kv_synced_tokens = std::max(0, ar.seq_tokens - 1);
        if (keep_going) {
            seal_and_sync(ar);
            maybe_save_decode_checkpoint(ar);
            if (drafter_ != nullptr && ar.seq_tokens > pre_sample_seq) {
                if (packed_decode[uidx].record_taps) {
                    ar.neural_synced_pos = ar.seq_tokens;
                }
                if (ar.slot_id < max_suffix_slots) {
                    drafter_->observe_slot(ar.slot_id, pre_sample_seq, tok_arr, nullptr,
                                           runtime_.stream());
                    ar.suffix_synced_pos = ar.seq_tokens;
                }
            }
        } else {
            for (std::size_t i = 0; i < active_.size(); ++i) {
                if (active_[i].get() == &ar) {
                    finish_active(i, reason, true);
                    break;
                }
            }
        }
    }
}

void Loop::preempt_one_victim() {
    discard_pending_batch_draft();
    std::vector<KvSlotSnapshot> snaps = kv_pool_.active_slot_snapshots();
    for (KvSlotSnapshot& s : snaps) {
        for (const auto& ar : active_) {
            if (ar && ar->slot_id == s.slot_id) {
                s.generated_tokens = static_cast<int32_t>(ar->req->committed_gen.size());
                s.computed_tokens = ar->is_prefilling ? ar->prefill_pos : ar->seq_tokens;
                s.is_prefilling = ar->is_prefilling;
                break;
            }
        }
    }
    const int32_t vid = plan::victim_cost_aware(snaps);
    if (vid < 0) return;
    std::size_t vidx = active_.size();
    for (std::size_t i = 0; i < active_.size(); ++i) {
        if (active_[i]->slot_id == vid) {
            vidx = i;
            break;
        }
    }
    if (vidx >= active_.size()) return;
    std::unique_ptr<ActiveReq> victim_ar = std::move(active_[vidx]);
    active_.erase(active_.begin() + static_cast<std::ptrdiff_t>(vidx));
    active_request_count_.store(static_cast<int>(active_.size()), std::memory_order_relaxed);

    (void)kv_pool_.preempt_slot(vid);
    reset_slot_and_drafter(vid);
    victim_ar->req->is_resumed = true;
    {
        std::lock_guard lock(mu_);
        waiting_.push_front(std::move(victim_ar->req));
        waiting_count_.store(static_cast<int>(waiting_.size()), std::memory_order_release);
    }
}

void Loop::finish_active(std::size_t idx, FinishReason reason, bool allow_seal) {
    if (idx >= active_.size()) return;
    std::unique_ptr<ActiveReq> ar = std::move(active_[idx]);
    active_.erase(active_.begin() + static_cast<std::ptrdiff_t>(idx));
    active_request_count_.store(static_cast<int>(active_.size()), std::memory_order_relaxed);

    if (allow_seal) {
        seal_and_sync(*ar);
        maybe_save_decode_checkpoint(*ar);
        if (ar->req->is_warm_only) {
            ar->req->warm_stats.parked = park_active_to_tier(*ar, true);
        }
    }

    const auto t_end = now();
    ar->req->stats.generated_tokens = static_cast<int>(ar->req->committed_gen.size());
    if (ar->req->saw_first_token) {
        ar->req->stats.decode_s = ar->req->stats.generated_tokens > 1
                                      ? std::chrono::duration<double>(t_end - ar->req->decode_t0).count()
                                      : 0.0;
    } else {
        ar->req->stats.prefill_s = std::chrono::duration<double>(t_end - ar->req->submitted_at).count();
        ar->req->stats.ttft_s = ar->req->stats.prefill_s;
    }
    if (reason == FinishReason::cancelled && ar->req->cancel.is_stop_sequence()) {
        reason = FinishReason::stop;
    }
    ar->req->stats.finish = reason;
    {
        std::lock_guard dlk(ar->req->done_mu);
        ar->req->done = true;
    }
    ar->req->done_cv.notify_all();

    if (allow_seal && !ar->req->is_warm_only && store_ != nullptr &&
        store_->kind() == tier::Kind::disk) {
        (void)park_active_to_tier(*ar, false);
    }
    const int kv_tokens = std::min(ar->kv_synced_tokens, static_cast<int>(ar->all_tokens.size()));
    const bool keep_idle_slot0 = allow_seal && ar->slot_id == 0 && active_.empty() &&
                                 cfg_.cache_isolation != tier::CacheIsolation::off &&
                                 ar->req->max_new_tokens > 0 && kv_tokens > 0;
    if (keep_idle_slot0) {
        idle_slot0_.active = true;
        idle_slot0_.tenant_ns =
            cfg_.cache_isolation == tier::CacheIsolation::tenant ? ar->req->tenant_ns : 0ULL;
        idle_slot0_.tokens.assign(ar->all_tokens.begin(), ar->all_tokens.begin() + kv_tokens);
        idle_slot0_.image_digests = ar->req->image_digests;
        idle_slot0_.drafter_synced =
            (drafter_ != nullptr && ar->neural_synced_pos == ar->seq_tokens);
    } else {
        invalidate_pending_batch_draft_slot(ar->slot_id);
        kv_pool_.release_slot(ar->slot_id);
        reset_slot_and_drafter(ar->slot_id);
    }
}

void Loop::fail_active(std::size_t idx, std::exception_ptr ep) {
    if (idx >= active_.size()) return;
    std::unique_ptr<ActiveReq> ar = std::move(active_[idx]);
    active_.erase(active_.begin() + static_cast<std::ptrdiff_t>(idx));
    active_request_count_.store(static_cast<int>(active_.size()), std::memory_order_relaxed);

    invalidate_pending_batch_draft_slot(ar->slot_id);
    kv_pool_.release_slot(ar->slot_id);
    reset_slot_and_drafter(ar->slot_id);
    {
        std::lock_guard dlk(ar->req->done_mu);
        ar->req->error = ep;
        ar->req->done = true;
    }
    ar->req->done_cv.notify_all();
}

void Loop::worker_tick() {
    handle_control_cmds();
    try_admit_waiting();

    int decode_count = 0;
    int prefill_count = 0;
    std::size_t prefill_idx = active_.size();
    int min_prefill_rem = std::numeric_limits<int>::max();
    for (std::size_t i = 0; i < active_.size(); ++i) {
        if (!active_[i]->is_prefilling) {
            ++decode_count;
            continue;
        }
        ++prefill_count;
        const int rem = active_[i]->target_prefill_tokens - active_[i]->prefill_pos;
        if (prefill_idx == active_.size()) {
            prefill_idx = i;
            min_prefill_rem = rem;
        } else if (plan::should_yield(min_prefill_rem, rem, active_[prefill_idx]->yields_so_far)) {
            ++active_[prefill_idx]->yields_so_far;
            prefill_idx = i;
            min_prefill_rem = rem;
        }
    }

    if (decode_count == 0) burst_idle_ = true;
    const bool drain_prefill_burst =
        burst_idle_ && prefill_count > 0 &&
        (decode_count == 0 || min_prefill_rem <= cfg_.prefill_chunk_tokens);
    const int decode_ratio = decode_count >= k_interleave_high_decode_slots ? 3 : 2;
    const bool short_prefill_mixed = (min_prefill_rem <= cfg_.prefill_chunk_tokens);
    const bool allow_mixed_this_tick =
        short_prefill_mixed || (prefill_chunks_since_decode_ == 0);
    if (prefill_idx < active_.size() && decode_count > 0 && allow_mixed_this_tick &&
        batch_spec_.supports_packed_prefill() && active_[prefill_idx]->req->images.empty()) {
        has_batch_prev_step_end_ = false;
        burst_idle_ = false;
        step_mixed_batch(prefill_idx);
        // For short single-chunk prefills (tool outputs), keep draining in mixed mode.
        // For long multi-chunk prefills, alternate with batched speculative decode bursts so
        // concurrent decoding agents retain DFlash2 + Suffix acceleration (~150+ tok/s vs 14 tok/s).
        prefill_chunks_since_decode_ = short_prefill_mixed ? 0 : 1;
        return;
    }
    if (prefill_idx < active_.size() &&
        (decode_count == 0 || drain_prefill_burst || prefill_chunks_since_decode_ == 0)) {
        has_batch_prev_step_end_ = false;
        if (prefill_count >= 2 && batch_spec_.supports_packed_prefill()) {
            step_prefill_batch(prefill_idx, decode_count);
        } else {
            step_prefill(*active_[prefill_idx]);
        }
        if (decode_count > 0) ++prefill_chunks_since_decode_;
        return;
    }
    burst_idle_ = false;
    if (decode_count > 0) {
        for (int d = 0; d < decode_ratio; ++d) {
            step_batched_decode();
            if (active_.empty()) break;
        }
        prefill_chunks_since_decode_ = 0;
    }
}

}  // namespace seppia::engine
