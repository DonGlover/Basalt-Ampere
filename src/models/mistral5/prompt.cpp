// src/models/mistral5/prompt.cpp - the prompt path's buffers, its borrowing from the tier, its products and the staging
// of the experts off the card (prompt.hpp).
#include "models/mistral5/prompt.hpp"

#include "basalt/core/device_take.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/memcpy_batch.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/log.hpp"
#include "basalt/models/mistral5/kernels.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/prompt_iq.hpp"
#include "models/mistral5/session_internal.hpp"

#include <cublas_v2.h>

#include <algorithm>
#include <numeric>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;
namespace mx = basalt::prefill::mxfp8;
namespace mmq = basalt::prefill::mmq;

namespace {

constexpr uint64_t kBlasWorkspace = 32ull << 20;

constexpr int kTypeMxfp4 = 39;
// Below sm_89 the FP8 tensor cores are missing: each dense MXFP8 matrix is expanded to BF16 (exactly) into a working
// buffer and multiplied by cuBLAS against BF16 rows.  The MXFP4 experts run through MMQ on the int8 tensor cores; when
// one second card computes the prompt's pairs (prompt_peer.cpp), both cards use the FP16 fallback GEMM instead
// (prefill/moe_mxfp8.cu).  kInt8Rows rows of the dense MLP's FP32 H are held between the two products.
constexpr bool kPreSm89 = BASALT_CUDA_CC < 89;
constexpr int64_t kInt8Rows = 4096;
constexpr int64_t kDenseBytes = 128ll << 20;
constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kMargin = 256 * kMiB;   // beside the path's own bytes: the products' launch scratch

// A chunk's own bytes in a pass beside chunk 0: its streams and its rows.
uint64_t pass_row_bytes(const Geometry& g) { return (uint64_t) kStreams * g.n_embd * 4 + 2 * 4; }

}  // namespace

static_assert(PromptPath::kMaxChunk == kGridRows, "a grid chunk is one chunk of the prompt path");

PromptPath::PromptPath(Mistral5Model& m) : m_(m), w_(std::make_unique<Work>()) {}

PromptPath::~PromptPath() {
    if (copy_) cudaStreamSynchronize(copy_);
    free_all();
    close_peer_run();
    for (cudaEvent_t e : {copied_[0], copied_[1], done_[0], done_[1], staged_})
        if (e) cudaEventDestroy(e);
    if (io_h_) cudaFreeHost(io_h_);
    if (ids_h_) cudaFreeHost(ids_h_);
    cpu_wait();
    if (lat_h_) cudaFreeHost(lat_h_);
    if (cpu_out_) cudaFreeHost(cpu_out_);
    if (ids_d_) cudaFree(ids_d_);
    if (acts_) platform::free_aligned(acts_);
    if (blas_) cublasDestroy((cublasHandle_t) blas_);
    if (copy_) cudaStreamDestroy(copy_);
    const auto& peers = m_.tier()->peers();
    for (size_t c = 0; c < bounce_.st.size(); ++c) {
        int prev = 0;
        cudaGetDevice(&prev);
        cudaSetDevice(peers[c]->device());
        if (bounce_.st[c]) {
            cudaStreamSynchronize(bounce_.st[c]);
            cudaStreamDestroy(bounce_.st[c]);
        }
        for (int b = 0; b < 2; ++b)
            if (bounce_.out[c * 2 + b]) cudaEventDestroy(bounce_.out[c * 2 + b]);
        cudaSetDevice(prev);
    }
    if (bounce_.host) cudaFreeHost(bounce_.host);
}

bool PromptPath::open_bounce(std::string& err) {
    core::ExpertTier* tier = m_.tier();
    if (!tier || tier->peers().empty() || tier->peer_homes() <= 0) return true;
    const auto& peers = tier->peers();
    bounce_.st.assign(peers.size(), nullptr);
    bounce_.out.assign(peers.size() * 2, nullptr);
    int prev = 0;
    cudaGetDevice(&prev);
    bool ok = true;
    for (size_t c = 0; c < peers.size() && ok; ++c) {
        cudaSetDevice(peers[c]->device());
        ok = cudaStreamCreateWithFlags(&bounce_.st[c], cudaStreamNonBlocking) == cudaSuccess &&
             cudaEventCreateWithFlags(&bounce_.out[c * 2], cudaEventDisableTiming) == cudaSuccess &&
             cudaEventCreateWithFlags(&bounce_.out[c * 2 + 1], cudaEventDisableTiming) == cudaSuccess;
    }
    cudaSetDevice(prev);
    // a second card whose memory the main card reaches, and the other way: its experts are copied card to card in one hop in
    // place of two through the bounce. Peer access is enabled here for each pair that allows it.
    direct_.assign(peers.size(), 0);
    const auto reach = [&](int from, int to) {
        int can = 0;
        if (cudaDeviceCanAccessPeer(&can, from, to) != cudaSuccess || !can) {
            cudaGetLastError();
            return false;
        }
        int cur = 0;
        cudaGetDevice(&cur);
        cudaSetDevice(from);
        const cudaError_t e = cudaDeviceEnablePeerAccess(to, 0);
        cudaGetLastError();
        cudaSetDevice(cur);
        return e == cudaSuccess || e == cudaErrorPeerAccessAlreadyEnabled;
    };
    for (size_t c = 0; c < peers.size(); ++c)
        direct_[c] = reach(m_.device(), peers[c]->device()) && reach(peers[c]->device(), m_.device()) &&
                     core::peer_copy_verified(peers[c]->device(), copy_);
    basalt::log::info("basalt mistral5", "the prompt's staging copies the experts of %d of %zu second cards card to card, the others through the host",
                      (int) std::count(direct_.begin(), direct_.end(), 1), peers.size());
    const size_t bytes = (size_t) 2 * tier->peer_homes() * m_.stage_slot();
    if (!ok || cudaHostAlloc((void**) &bounce_.host, bytes, cudaHostAllocPortable) != cudaSuccess) {
        cudaGetLastError();
        bounce_.host = nullptr;
        err = "cannot pin the prompt's bounce of the second card's experts (" + std::to_string(bytes >> 20) + " MiB)";
        return false;
    }
    bounce_.n = tier->peer_homes();
    return true;
}

bool PromptPath::init(std::string& err) {
    if (cudaStreamCreateWithFlags(&copy_, cudaStreamNonBlocking) != cudaSuccess) {
        err = "cannot create the prompt's copy stream";
        return false;
    }
    for (cudaEvent_t* e : {&copied_[0], &copied_[1], &done_[0], &done_[1], &staged_})
        if (cudaEventCreateWithFlags(e, cudaEventDisableTiming) != cudaSuccess) {
            err = "cannot create the prompt's events";
            return false;
        }
    if (cudaHostAlloc((void**) &io_h_, (size_t) 2 * kMaxChunk * 4, cudaHostAllocDefault) != cudaSuccess) {
        io_h_ = nullptr;
        err = "cannot pin the prompt's staging";
        return false;
    }
    // Routed-only reads: every MoE layer on the int8 products, no second card. A layer's choices and latent rows come back
    // to the host, which picks the experts to copy in and those the CPU pool computes.
    const auto& layers = m_.pack().experts;
    const auto mxfp4 = [](const ExpertLayer& e) { return e.gu_type == kTypeMxfp4 && e.d_type == kTypeMxfp4; };
    if (kPreSm89 && m_.tier()->peers().empty() && std::all_of(layers.begin(), layers.begin() + m_.geo().n_moe, mxfp4)) {
        const Geometry& g = m_.geo();
        const size_t R = kRoutedOnlyRows;
        if (cudaHostAlloc((void**) &ids_h_, R * g.n_used * 4, cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc((void**) &lat_h_, R * g.n_latent * 4, cudaHostAllocDefault) != cudaSuccess ||
            cudaMalloc((void**) &ids_d_, R * g.n_used * 4) != cudaSuccess ||
            !(acts_ = (uint8_t*) platform::alloc_aligned(R * bk::cpu::kNativeActBytes, 64))) {
            cudaGetLastError();
            err = "cannot allocate the short reads' buffers";
            return false;
        }
        cnt_.assign((size_t) g.n_expert, 0);
        job_of_.assign((size_t) g.n_expert, -1);
        cpu_dst_.assign(R * g.n_used, 0);
        quant_.assign(R, 0);
        jobs_.reserve((size_t) g.n_expert);
        routed_from_ = kRoutedFrom;
    }
    cublasHandle_t h = nullptr;
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) {
        err = "cannot open cuBLAS for the prompt path";
        return false;
    }
    blas_ = h;
    cublasSetMathMode(h, CUBLAS_DEFAULT_MATH);
    // The MTP layer runs on the window path. Its MXFP4 weights do not require full-layer prompt staging.
    selective_ = !m_.tier()->peer() && std::none_of(layers.begin(), layers.begin() + m_.geo().n_moe, mxfp4);
    return open_bounce(err) && open_peer_run();
}

// The bytes of the buffers alloc_all takes (the staging apart), with or without the below-sm_89 int8 expert buffers.
uint64_t buffer_bytes_for(const Geometry& g, int64_t context, int rows, bool int8) {
    const int64_t R = rows, P = R * g.n_used, LT = g.n_latent;
    const int64_t wide = std::max<int64_t>((int64_t) g.n_head * g.head_dim, 2 * (int64_t) g.n_embd);   // mx8's widest input
    Work w;
    uint64_t sum = 0;
    work_layout(w, g, rows, context, nullptr, &sum);
    sum += mx::act_bytes(R, wide);
    sum += 16 + bk::moe_sort_scratch((int) P, g.n_expert) + 2 * (uint64_t) (g.n_expert + 1) * 4 + 3 * (uint64_t) P * 4 + 6 * 256;
    sum += mx::act_bytes(R, LT);
    if (kPreSm89 && int8) {
        const int64_t Q = std::min(R, kInt8Rows) * g.n_used, F = g.n_ff_exp;
        const int64_t H = std::max(Q * F, std::min<int64_t>(R, kInt8Rows) * std::max<int64_t>(g.n_ff, g.n_ff_exp));
        int device = 0;
        cudaGetDevice(&device);
        sum += mmq::q8_bytes(Q, LT) + mmq::q8_bytes(Q, F) + (uint64_t) H * 4 + (uint64_t) Q * 4 +
               mmq::Context::fixup_bytes(device);
    }
    if (kPreSm89) {
        if (!int8) {
            const int64_t H = std::min<int64_t>(R, kInt8Rows) * std::max<int64_t>(g.n_ff, g.n_ff_exp);
            sum += (uint64_t) H * 4;
        }
        sum += 2 * (uint64_t) kDenseBytes;
    }
    sum += 2 * (uint64_t) g.n_moe * g.n_expert * sizeof(void*);
    sum += (uint64_t) R * g.n_embd * 2 + kBlasWorkspace;
    return sum + 32 * kMiB;   // the allocations' granules
}

uint64_t PromptPath::buffer_bytes(const Geometry& g, int64_t context, int rows) {
    return buffer_bytes_for(g, context, rows, true);
}

uint64_t PromptPath::reserve_bytes(const Geometry& g, int64_t context) {
    return buffer_bytes(g, context, kHomeChunk) + kMargin;
}

// With a second card computing (prompt_peer.cpp), the choices' split and its parts beside.
uint64_t PromptPath::work_bytes(int rows) const {
    const Geometry& g = m_.geo();
    const uint64_t peer = pr_.enabled ? 2 * ((uint64_t) rows * g.n_latent * 4 + 2 * (uint64_t) rows * g.n_used * 4) : 0;
    return buffer_bytes_for(g, m_.context(), rows, !pr_.enabled) + peer;
}

cudaError_t PromptPath::alloc_all() {
    const Geometry& g = m_.geo();
    const int64_t R = rows_, P = R * g.n_used, LT = g.n_latent;
    const int64_t wide = std::max<int64_t>((int64_t) g.n_head * g.head_dim, 2 * (int64_t) g.n_embd);   // mx8's widest input
    bool ok = work_layout(*w_, g, rows_, m_.context(), &bufs_, nullptr);
    const auto a = [&](size_t b) { return core::device_take(bufs_, b, ok); };
    xq_ = a(mx::act_bytes(R, wide));
    bounds1_ = (int32_t*) a(8);
    blk1_ = (int32_t*) a(8);
    eb_.sort_scr = a(bk::moe_sort_scratch((int) P, g.n_expert));
    eb_.bounds = (int32_t*) a((size_t) (g.n_expert + 1) * 4);
    eb_.tok = (int32_t*) a((size_t) P * 4), eb_.dst = (int32_t*) a((size_t) P * 4), eb_.exp = (int32_t*) a((size_t) P * 4);
    eb_.xq_h = w_->proj;
    eb_.blk = (int32_t*) a((size_t) (g.n_expert + 1) * 4);
    xq_lat_ = a(mx::act_bytes(R, LT));
    if (kPreSm89) {
        const int64_t dense_H = std::min<int64_t>(R, kInt8Rows) * std::max<int64_t>(g.n_ff, g.n_ff_exp);
        int64_t H = dense_H;
        if (!pr_.enabled) {
            const int64_t Q = std::min(R, kInt8Rows) * g.n_used, F = g.n_ff_exp;
            H = std::max(Q * F, dense_H);
            xq_int8_ = a(mmq::q8_bytes(Q, LT)), xq_h_ = a(mmq::q8_bytes(Q, F));
            iota_ = (int32_t*) a((size_t) Q * 4);
            if (ok) {
                std::vector<int32_t> iota((size_t) Q);
                std::iota(iota.begin(), iota.end(), 0);
                ok = cudaMemcpy(iota_, iota.data(), iota.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess;
            }
            if (!mmq_) mmq_ = std::make_unique<mmq::Context>();
            ok = ok && mmq_->reserve_fixup();
            if (ok) mmq::load(kTypeMxfp4, F, true), mmq::load(kTypeMxfp4, LT, true);
        }
        h_ = (float*) a((size_t) H * 4);
        dense_x_ = (uint16_t*) a((size_t) kDenseBytes), dense_w_ = (uint16_t*) a((size_t) kDenseBytes);
    }
    up_ptrs_ = (const void**) a((size_t) g.n_moe * g.n_expert * sizeof(void*));
    dn_ptrs_ = (const void**) a((size_t) g.n_moe * g.n_expert * sizeof(void*));
    xb_ = (uint16_t*) a((size_t) R * g.n_embd * 2);
    blas_ws_ = a(kBlasWorkspace);
    if (pr_.enabled) {
        pr_.mine = (int32_t*) a((size_t) 2 * P * 4);
        pr_.theirs = (int32_t*) a((size_t) 2 * P * 4);
        pr_.part_main = (float*) a((size_t) 2 * R * LT * 4);
    }
    if (!ok) {
        const cudaError_t status = cudaGetLastError();
        return status == cudaSuccess ? cudaErrorUnknown : status;
    }
    plan_rows_ = 0;
    return cudaSuccess;
}

void PromptPath::free_all() {
    for (void* p : bufs_) cudaFree(p);
    bufs_.clear();
    if (file_buf_) cudaFreeHost(file_buf_);
    file_buf_ = nullptr;
    if (staging_) cudaFree(staging_);
    staging_ = nullptr;
    stage_n_ = 0;
    *w_ = Work{};
    eb_ = ExpertBufs{};
    xq_int8_ = xq_h_ = nullptr;
    h_ = nullptr;
    iota_ = nullptr;
    pass_streams_.clear();
    pass_io_.clear();
    hold_ = false;
}

int PromptPath::pass_limit() const { return selective_ ? 1 : kPassChunks; }

void PromptPath::use(int s) {
    w_->streams = pass_streams_[(size_t) s];
    w_->io = pass_io_[(size_t) s];
}

bool PromptPath::begin(cudaStream_t st, int rows, bool& windows, std::string& err) {
    // the buffers' rows: the read's, in steps of kMinChunk, at most kMaxChunk
    // a fresh read, or one too long for the routed-only read before it, tries the widest buffers and its staging again
    if (!began_ || (routed_only_ && rows > kRoutedOnlyRows)) {
        fit_ = kMaxChunk;
        // a routed-only read copies a layer's experts in just before their products
        stage_layers_ = rows <= kRoutedOnlyRows && routed_from_ > 0 ? 1 : 2;
    }
    const int want = std::min(fit_, (std::max(rows, 1) + kMinChunk - 1) / kMinChunk * kMinChunk);
    if (began_ && rows_ >= want) return true;
    if (began_ && !end(st, err)) return false;
    rows_ = want;
    const Geometry& g = m_.geo();
    core::ExpertTier* tier = m_.tier();
    const int NE = g.n_expert, NL = g.n_moe;
    const uint64_t slot = m_.stage_slot();
    if (cudaStreamSynchronize(st) != cudaSuccess || !m_.experts()->prompt_begin(st, err) || cudaStreamSynchronize(st) != cudaSuccess) {
        if (err.empty()) err = "the session stream failed";
        return false;
    }
    tier->settle();
    pr_.active = pr_.enabled;
    pr_.calls = 0;
    pr_.pending.clear();
    if (pr_.active) open_peer_staging(slot);
    // a layer's page-locked RAM experts the second card takes: every other one, at most what its staging holds
    const auto x_of = [&](int pinned) { return std::min(pinned / 2, pr_.xcap); };
    const auto fallback = [&] {
        free_all();
        if (!restore_tier(st, err)) return false;
        basalt::log::warn("basalt mistral5", "no room for prompt buffers and staging, reading in decode windows");
        windows = true;
        return true;
    };
    const auto most_off = [&] {
        int most = 0;
        for (int l = 0; l < NL; ++l) {
            int n = 0, pin = 0;
            for (int e = 0; e < NE; ++e) {
                const core::ExpertTier::Source src = tier->locate(l, e);
                const bool off = src.dev == nullptr && !(pr_.active && src.peer);
                n += off;
                pin += off && !src.peer && pr_.xcap > 0 && tier->pinned_blob(l, e) != nullptr;
            }
            n -= x_of(pin);
            most = std::max(most, n);
        }
        return selective_ ? std::min(most, iq::kGroup) : most;
    };
    // the room: the buffers, and the staging rings of the experts off the card, which grows as the tier lends
    uint64_t own = work_bytes(rows_) + kMargin;
    int most = most_off();
    // the streams of the chunks beside the first one of a pass (a pass copies each layer's experts in once for all of them)
    uint64_t extra = most > 0 ? (uint64_t) (std::min(pass_limit(), (rows + rows_ - 1) / rows_) - 1) * rows_ * pass_row_bytes(g) : 0;
    for (int round = 0;; ++round) {
        const uint64_t need = own + extra + (uint64_t) stage_layers_ * (uint64_t) most * slot;   // above the tier's floor
        size_t free_b = 0, total_b = 0;
        if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
            err = "cannot query free memory for the prompt path";
            return false;
        }
        const uint64_t avail = free_b > tier->free_floor() ? free_b - tier->free_floor() : 0;
        if (avail >= need) break;
        // lending takes the deepest slots first, so the staging grows only once the layers with the fewest copies give
        // some up: each round asks for what the experts off the card need by then
        const uint64_t short_b = need - avail;
        // Partial: the prompt path keeps its staging in whatever room it gets, so a tier that cannot cover the
        // whole request still gives up the copies it can (a single copy layer often fits what two do not).
        const bool lent = round < 8 && tier->partial_lend() && tier->lend(need, /*allow_partial=*/true);
        if (!lent && extra > 0) {   // the extra chunks' streams are only worth the room the card can give for them
            extra = 0;
            round = -1;
            continue;
        }
        if (!lent && rows_ > kMinChunk) {   // narrower buffers: more chunks, each with the same copies
            rows_ = fit_ = std::max(kMinChunk, rows_ / 2);
            basalt::log::info("basalt mistral5", "prompt path: chunks of %d rows (the card is %llu MiB short for wider)", rows_,
                              (unsigned long long) (short_b >> 20));
            own = work_bytes(rows_) + kMargin;
            round = -1;
            continue;
        }
        if (!lent && !selective_ && stage_layers_ > 1) {   // one staging ring instead of two: half the expert copies
            stage_layers_ = 1;
            rows_ = fit_ = want;
            own = work_bytes(rows_) + kMargin;
            basalt::log::info("basalt mistral5", "prompt path: one staging layer (the card is %llu MiB short for two)",
                              (unsigned long long) (short_b >> 20));
            round = -1;
            continue;
        }
        if (!lent) {
            basalt::log::warn("basalt mistral5", "prompt path: %llu MiB short after %d lends (%d experts a layer off the card)",
                              (unsigned long long) (short_b >> 20), round, most);
            return fallback();
        }
        tier->settle();
        most = most_off();
    }
    // The chunks keep the single-chunk row boundaries (each takes the rows one chunk after the other would), so a pass of
    // several reads the same numbers. Their streams were lent room above where the tier could give it; else the room left.
    int pass = 1;
    if (!selective_ && most > 0 && rows > rows_) {
        size_t free_b = 0, total_b = 0;
        if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
            err = "cannot query free memory for prompt passes";
            return false;
        }
        const uint64_t need = tier->free_floor() + own + (uint64_t) stage_layers_ * (uint64_t) most * slot;
        const uint64_t spare = free_b > need ? free_b - need : 0;
        pass = (int) std::min<uint64_t>({(uint64_t) kMaxPass, 1 + spare / (rows_ * pass_row_bytes(g)),
                                        (uint64_t) ((rows + rows_ - 1) / rows_)});
    }
    if (!m_.experts()->prompt_begin(st, err) || cudaStreamSynchronize(st) != cudaSuccess) return false;
    cudaError_t status = alloc_all();
    // a sort that leaves pairs out (the CPU's) leaves the tail of tok as it was: the quantize pass reads it all
    if (status == cudaSuccess && routed_from_ > 0) status = cudaMemsetAsync(eb_.tok, 0, (size_t) rows_ * g.n_used * 4, st);
    stage_n_ = most;
    if (status == cudaSuccess && most > 0) {
        const size_t bytes = (size_t) stage_layers_ * (size_t) most * slot + 4096;   // zeroed past the last blob: the products read past it
        status = cudaMalloc((void**) &staging_, bytes);
        if (status == cudaSuccess) status = cudaMemsetAsync(staging_, 0, bytes, st);
    }
    if (status != cudaSuccess) {
        cudaGetLastError();
        if (status == cudaErrorMemoryAllocation) return fallback();
        free_all();
        err = std::string("cannot prepare the prompt buffers: ") + cudaGetErrorString(status);
        return false;
    }
    pass_streams_.assign(1, w_->streams);
    pass_io_.assign(1, w_->io);
    if (selective_) {
        if (most && tier->reads_open() &&
            cudaHostAlloc((void**) &file_buf_, 2 * (size_t) most * slot, cudaHostAllocDefault) != cudaSuccess) {
            cudaGetLastError();
            file_buf_ = nullptr;   // mapped file fallback
        }
        began_ = true;
        return true;
    }
    for (int s = 1; s < pass; ++s) {
        bool ok = true;
        float* sb = (float*) core::device_take(bufs_, (size_t) rows_ * kStreams * g.n_embd * 4, ok);
        int32_t* io = ok ? (int32_t*) core::device_take(bufs_, (size_t) 2 * rows_ * 4, ok) : nullptr;
        if (!ok) {   // fewer chunks a pass: those that fit
            if (cudaGetLastError() == cudaErrorMemoryAllocation) break;
            free_all();
            err = "cannot allocate the prompt pass";
            return false;
        }
        pass_streams_.push_back(sb);
        pass_io_.push_back(io);
    }
    if (pass_cap() > 1)
        basalt::log::info("basalt mistral5", "prompt path: passes of %d chunks of %d rows (the experts off the card copied in once a "
                          "pass)", pass_cap(), rows_);
    ram_.assign((size_t) NL, {});
    off_k_.assign((size_t) NL, std::vector<int32_t>((size_t) NE, -1));
    std::vector<const void*> up((size_t) NL * NE), dn((size_t) NL * NE);
    std::vector<const void*> pup, pdn;
    std::vector<uint8_t> pmap;
    if (pr_.active) pup.assign((size_t) NL * NE, nullptr), pdn.assign((size_t) NL * NE, nullptr), pmap.assign((size_t) NL * NE, 0);
    pr_.pram.assign((size_t) NL, {});
    for (int l = 0; l < NL; ++l) {
        int k = 0, nb = 0;
        int pin = 0;
        if (pr_.xcap > 0)
            for (int e = 0; e < NE; ++e) {
                const core::ExpertTier::Source src = tier->locate(l, e);
                pin += !src.dev && !src.peer && tier->pinned_blob(l, e) != nullptr;
            }
        const int xl = x_of(pin);
        int seen = 0, taken = 0;
        for (int e = 0; e < NE; ++e) {
            const core::ExpertTier::Source src = tier->locate(l, e);
            const uint8_t* dev = src.dev;
            const size_t at = (size_t) l * NE + e;
            if (!dev && !src.peer && taken < xl && tier->pinned_blob(l, e) != nullptr && (seen++ & 1) == 0) {
                // a RAM expert the second card stages over its own link and computes
                const uint8_t* p = pr_.pstaging + ((size_t) (l & 1) * pr_.xcap + taken) * slot;
                pr_.pram[(size_t) l].push_back({taken++, tier->host_blob(l, e), m_.pack().experts[(size_t) l].blob_bytes});
                pmap[at] = 1, pup[at] = p, pdn[at] = p + m_.pack().experts[(size_t) l].layout.down_off;
                continue;
            }
            if (!dev && pr_.active && src.peer) {   // the second card computes it where it lives
                pmap[at] = 1, pup[at] = src.peer, pdn[at] = src.peer + m_.pack().experts[(size_t) l].layout.down_off;
                continue;
            }
            if (!dev) {
                off_k_[(size_t) l][(size_t) e] = k;
                dev = staging_ + ((size_t) (l % stage_layers_) * stage_n_ + k) * slot;
                Staged x{k++, tier->host_blob(l, e), m_.pack().experts[(size_t) l].blob_bytes};
                x.batch = x.host && tier->pinned_blob(l, e) != nullptr;
                if (!x.host) {   // a second card's home
                    if (!src.peer || nb >= bounce_.n) {
                        free_all();
                        err = "expert " + std::to_string(e) + " of layer " + std::to_string(l) + " has no place to copy from";
                        return false;
                    }
                    x.peer = src.peer, x.card = tier->peer_card_index(l), x.bk = nb++;
                }
                ram_[(size_t) l].push_back(x);
            }
            up[(size_t) l * NE + e] = dev;
            dn[(size_t) l * NE + e] = dev + m_.pack().experts[(size_t) l].layout.down_off;
        }
    }
    if (pr_.active && !write_peer_tables(up, dn, pup, pdn, pmap, st)) {
        free_all();
        err = "cannot write the second card's prompt tables";
        return false;
    }
    cudaMemcpyAsync((void*) up_ptrs_, up.data(), up.size() * sizeof(void*), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync((void*) dn_ptrs_, dn.data(), dn.size() * sizeof(void*), cudaMemcpyHostToDevice, st);
    if (cudaStreamSynchronize(st) != cudaSuccess) {
        free_all();
        err = "cannot write the prompt's expert tables";
        return false;
    }
    // routed-only staging: a short read with every expert off the card in RAM (page-locked or not)
    routed_only_ = most > 0 && rows <= kRoutedOnlyRows && pass_cap() == 1 && routed_from_ > 0;
    for (int l = 0; routed_only_ && l < NL; ++l)
        for (const Staged& x : ram_[(size_t) l])
            if (!x.host) routed_only_ = false;
    if (routed_only_) {
        seen_.assign((size_t) stage_n_, 0);
        ++ro_reads_;
    }
    began_ = true;
    return true;
}

bool PromptPath::end(cudaStream_t st, std::string& err) {
    if (!began_) return true;
    began_ = false;
    // what routed-only reads copied in and what the CPU computed, for the first reads and every hundredth
    cpu_wait();
    if (routed_only_ && (ro_reads_ <= 5 || ro_reads_ % 100 == 0))
        basalt::log::info("basalt mistral5",
                          "routed-only staging: read %llu, %.1f experts a layer copied in, %.1f computed by the CPU "
                          "(%.1f pairs) on average",
                          (unsigned long long) ro_reads_, ro_layers_ ? (double) ro_copies_ / (double) ro_layers_ : 0.0,
                          ro_layers_ ? (double) ro_cpu_experts_ / (double) ro_layers_ : 0.0,
                          ro_layers_ ? (double) ro_cpu_pairs_ / (double) ro_layers_ : 0.0);
    routed_only_ = false;
    cudaStreamSynchronize(st);
    cudaStreamSynchronize(copy_);
    end_peer();
    free_all();
    if (used_) {
        basalt::log::info("basalt mistral5", "prompt experts: %lld used, %lld copied, %lld from file",
                          (long long) used_, (long long) transfers_, (long long) file_count_);
        used_ = transfers_ = file_count_ = 0;
    }
    return restore_tier(st, err);
}

uint64_t PromptPath::held_bytes() const {
    if (!began_) return 0;
    return work_bytes(rows_) + (staging_ ? (uint64_t) stage_layers_ * (uint64_t) stage_n_ * m_.stage_slot() + 4096 : 0);
}

bool PromptPath::restore_tier(cudaStream_t st, std::string& err) {
    core::ExpertTier* tier = m_.tier();
    // Only a capacity shortfall can leave the copies lent. Decode windows can still read the experts from RAM.
    bool no_room = false;
    if (!tier->reclaim(err, true, &no_room)) {
        if (!no_room) return false;
        basalt::log::warn("basalt mistral5", "the caches kept part of the expert copies: %s", err.c_str());
        err.clear();
    }
    tier->grow();
    if (!m_.experts()->prompt_begin(st, err)) return false;
    if (cudaStreamSynchronize(st) == cudaSuccess) return true;
    err = "cannot restore the expert tables after the prompt";
    return false;
}

void PromptPath::stage(const int32_t* tokens, int rows, int64_t pos0, cudaStream_t st) {
    cudaEventSynchronize(staged_);
    for (int i = 0; i < rows; ++i) {
        io_h_[i] = tokens ? tokens[i] : 0;
        io_h_[kMaxChunk + i] = (int32_t) (pos0 + i);
    }
    Work& w = *w_;
    cudaMemcpyAsync(w.io, io_h_, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(w.io + w.R, io_h_ + kMaxChunk, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaEventRecord(staged_, st);
}

void PromptPath::issue(int l) {
    const int b = l % stage_layers_;
    const uint64_t slot = m_.stage_slot();
    cudaStreamWaitEvent(copy_, done_[b], 0);
    // a layer's second-card homes are all on one card; where it reaches the main card they go card to card (below)
    int card = -1;
    for (const Staged& x : ram_[(size_t) l])
        if (!x.host) {
            card = x.card;
            break;
        }
    const bool direct = card >= 0 && !direct_.empty() && direct_[(size_t) card];
    // otherwise a second card's homes go out to the bounce first, on its own link, once the copies in of this half before have landed
    if (card >= 0 && !direct) {
        cudaSetDevice(m_.tier()->peers()[(size_t) card]->device());
        cudaStreamWaitEvent(bounce_.st[(size_t) card], copied_[b], 0);
        for (const Staged& x : ram_[(size_t) l]) {
            if (x.host) continue;
            batch_dst_.push_back(bounce_slot(b, x.bk));
            batch_src_.push_back(x.peer);
            batch_len_.push_back(x.bytes);
        }
        flush_copies(cudaMemcpyDeviceToHost, bounce_.st[(size_t) card]);
        cudaEventRecord(bounce_.out[(size_t) card * 2 + b], bounce_.st[(size_t) card]);
        cudaSetDevice(m_.device());
    }
    // the RAM homes: the page-locked ones in one call, any other (a file's memory) a call each
    for (const Staged& x : ram_[(size_t) l]) {
        if (!x.host) continue;
        uint8_t* to = staging_ + ((size_t) b * stage_n_ + x.k) * slot;
        if (x.batch) {
            batch_dst_.push_back(to);
            batch_src_.push_back(x.host);
            batch_len_.push_back(x.bytes);
        } else {
            cudaMemcpyAsync(to, x.host, x.bytes, cudaMemcpyHostToDevice, copy_);
        }
    }
    flush_copies(cudaMemcpyHostToDevice, copy_);   // before the wait below: they run while the second card's leg out is on its link
    if (direct) {   // one hop: the second card's memory into the staging, on the main card's copy stream
        for (const Staged& x : ram_[(size_t) l]) {
            if (x.host) continue;
            batch_dst_.push_back(staging_ + ((size_t) b * stage_n_ + x.k) * slot);
            batch_src_.push_back(x.peer);
            batch_len_.push_back(x.bytes);
        }
        flush_copies(cudaMemcpyDeviceToDevice, copy_);
    } else if (card >= 0) {
        cudaStreamWaitEvent(copy_, bounce_.out[(size_t) card * 2 + b], 0);
        for (const Staged& x : ram_[(size_t) l]) {
            if (x.host) continue;
            batch_dst_.push_back(staging_ + ((size_t) b * stage_n_ + x.k) * slot);
            batch_src_.push_back(bounce_slot(b, x.bk));
            batch_len_.push_back(x.bytes);
        }
        flush_copies(cudaMemcpyHostToDevice, copy_);
    }
    cudaEventRecord(copied_[b], copy_);
}

// The listed copies on `st` as one batched call: one call for a layer's hundreds of experts costs the host far less than a call
// each, which leaves the launches of the kernels behind it waiting. Where the runtime has no batched copy, or refuses the list,
// they go one by one, and so from then on in that direction. The bytes and where they land are the same either way.
void PromptPath::flush_copies(cudaMemcpyKind kind, cudaStream_t st) {
    if (batch_dst_.empty()) return;
    bool& ok = batch_ok_[kind == cudaMemcpyDeviceToHost ? 0 : kind == cudaMemcpyHostToDevice ? 1 : 2];
    if (!(ok && core::memcpy_batch_async(batch_dst_, batch_src_, batch_len_, st))) {
        ok = false;
        for (size_t i = 0; i < batch_dst_.size(); ++i) cudaMemcpyAsync(batch_dst_[i], batch_src_[i], batch_len_[i], kind, st);
    }
    batch_dst_.clear();
    batch_src_.clear();
    batch_len_.clear();
}

void PromptPath::start(cudaStream_t st) {
    start_peer();
    if (!staging_ || selective_) return;
    for (int b = 0; b < stage_layers_; ++b) cudaEventRecord(done_[b], st);   // the chunk before's last reads of the staging come first
    if (routed_only_) return;   // each layer copies in its own experts, in experts()
    for (int l = 0; l < std::min(stage_layers_, m_.geo().n_moe); ++l) issue(l);
}

// The one-matrix plan of a chunk's `rows` rows (bounds {0, rows} and its GEMM blocks), written when the rows change.
void PromptPath::plan_rows(int rows, cudaStream_t st) {
    if (rows == plan_rows_) return;
    const int32_t b[2] = {0, rows};
    cudaMemcpyAsync(bounds1_, b, 8, cudaMemcpyHostToDevice, st);   // pageable: copied before the call returns
    mx::plan_blocks(bounds1_, 1, blk1_, st);
    plan_rows_ = rows;
}

mx::Product PromptPath::one(const Mx8& m, const void* act, int rows) const {
    mx::Product p;
    p.base = m.w;
    p.w_rows = m.rows;
    p.w_cols = m.K;
    p.n = 1;
    p.act = act;
    p.act_rows = rows;
    p.bounds = bounds1_;
    p.blk_off = blk1_;
    p.blocks = mx::max_blocks(rows, 1);
    return p;
}

// y [rows][m.rows] = x [rows][m.K] . m^T: the weights and the rows in slices that fit the two working buffers.
void PromptPath::dense_bf16(const Mx8& m, const float* x, int rows, float* y, cudaStream_t st) {
    const int64_t K = m.K, fit = kDenseBytes / (2 * K);
    const int64_t n_step = fit / 16 * 16;
    for (int64_t n0 = 0; n0 < m.rows; n0 += n_step) {
        const int64_t n = std::min(n_step, m.rows - n0);
        mx::dequant_weights_bf16(m.w + (size_t) n0 * (K / 128) * 132, n, K, dense_w_, st);
        for (int r = 0; r < rows; r += (int) fit) {
            const int part = (int) std::min<int64_t>(fit, rows - r);
            bk::f32_to_bf16_bulk(x + (size_t) r * K, dense_x_, (int64_t) part * K, st);
            gemm_bf16(dense_w_, n, K, dense_x_, part, y + (size_t) r * m.rows + n0, m.rows, false, st);
        }
    }
}

void PromptPath::mx8(const Mx8& m, const float* x, int rows, float* y, cudaStream_t st) {
    if (kPreSm89) return dense_bf16(m, x, rows, y, st);
    plan_rows(rows, st);
    mx::quantize_tokens(x, rows, m.K, m.K, xq_, st);
    mx::Product p = one(m, xq_, rows);
    p.dst = y;
    p.ld_dst = m.rows;
    mx::run(p, st);
}

void PromptPath::mlp(const Mx8& up, const Mx8& down, const float* x, int rows, float* y, cudaStream_t st) {
    if (kPreSm89) {   // H in FP32 in the experts' buffer, which is free here
        for (int r = 0; r < rows; r += (int) kInt8Rows) {
            const int part = (int) std::min<int64_t>(kInt8Rows, rows - r);
            dense_bf16(up, x + (size_t) r * up.K, part, h_, st);
            relu2(h_, h_, (int64_t) part * up.rows, m_.geo().clamp, st);
            dense_bf16(down, h_, part, y + (size_t) r * down.rows, st);
        }
        return;
    }
    plan_rows(rows, st);
    mx::quantize_tokens(x, rows, up.K, up.K, xq_, st);
    mx::Product u = one(up, xq_, rows);
    u.relu2_act = eb_.xq_h;   // H [rows][up.rows] in MXFP8 planes straight from the product
    u.relu2_rows = rows;
    u.relu2_cap = m_.geo().clamp;
    mx::run(u, st);
    mx::Product d = one(down, eb_.xq_h, rows);
    d.dst = y;
    d.ld_dst = down.rows;
    mx::run(d, st);
}

void PromptPath::bf16(const uint16_t* w, int64_t n_out, int64_t K, const float* x, int rows, float* y, int64_t ld_y,
                      cudaStream_t st) {
    if (K > m_.geo().n_embd) throw std::runtime_error("mistral5 prompt bf16: K past the model width");
    bk::f32_to_bf16_bulk(x, xb_, (int64_t) rows * K, st);
    gemm_bf16(w, n_out, K, xb_, rows, y, ld_y, false, st);
}

// y [rows][ld_y] (+)= x [rows][K] . w^T on the BF16 tensor cores, FP32 accumulation.
void PromptPath::gemm_bf16(const uint16_t* w, int64_t n_out, int64_t K, const uint16_t* x, int rows, float* y, int64_t ld_y, bool accumulate,
                         cudaStream_t st) {
    const cublasHandle_t h = (cublasHandle_t) blas_;
    cublasSetStream(h, st);
    cublasSetWorkspace(h, blas_ws_, kBlasWorkspace);
    const float one = 1.0f, beta = accumulate ? 1.0f : 0.0f;
    const cublasStatus_t e = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) n_out, rows, (int) K, &one, w, CUDA_R_16BF, (int) K,
                                          x, CUDA_R_16BF, (int) K, &beta, y, CUDA_R_32F, (int) ld_y, CUBLAS_COMPUTE_32F,
                                          CUBLAS_GEMM_DEFAULT);
    if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("mistral5 prompt bf16: cuBLAS status " + std::to_string((int) e));
}

void PromptPath::route(const float* x, int rows, const uint16_t* router, const float* bias, const bk::RouterArgs& ra,
                       const uint16_t* lat_down, float* rlog, int32_t* ids, float* rw, float* lat, cudaStream_t st) {
    const Geometry& g = m_.geo();
    const int64_t E = g.n_embd, n = (int64_t) rows * E;
    bk::f32_to_bf16_bulk(x, xb_, n, st);
    gemm_bf16(lat_down, g.n_latent, E, xb_, rows, lat, g.n_latent, false, st);
    gemm_bf16(router, g.n_expert, E, xb_, rows, rlog, g.n_expert, false, st);
    bf16_lo(x, xb_, n, st);
    gemm_bf16(router, g.n_expert, E, xb_, rows, rlog, g.n_expert, true, st);
    bk::router_select(rlog, bias, rows, ra, ids, rw, st);
    pr_.lat_src = lat;
    pr_.rw_src = rw;
}

size_t ExpertBufs::hidden_bytes(const Geometry& g, int rows) {
    return std::max(mx::act_bytes((int64_t) rows * g.n_used, g.n_ff_exp), mx::act_bytes(rows, g.n_ff));
}

void expert_products(const Geometry& g, const ExpertBufs& b, const unsigned long long* up_blobs,
                     const unsigned long long* dn_blobs, const void* xq_lat, int64_t lat_rows, const int32_t* ids, int rows,
                     int64_t max_pairs, float* out, cudaStream_t st) {
    const int NE = g.n_expert, LT = g.n_latent, F = g.n_ff_exp;
    bk::moe_sort(ids, rows, g.n_used, NE, b.sort_scr, b.bounds, b.tok, b.dst, b.exp, st);
    mx::plan_blocks(b.bounds, NE, b.blk, st);
    mx::Product up;   // W4A8: the experts' MXFP4 codes widened to E4M3 on the FP8 block-scaled MMA
    up.blobs = up_blobs;
    up.w_rows = F;
    up.w_cols = LT;
    up.n = NE;
    up.act = xq_lat;
    up.act_rows = lat_rows;
    up.bounds = b.bounds;
    up.blk_off = b.blk;
    up.blocks = mx::max_blocks(max_pairs, NE);
    up.ids = b.tok;
    up.w_mxfp4 = true;
    up.relu2_act = b.xq_h;   // the squared ReLU rounded to MXFP8 in the product's epilogue: H never lands in FP32
    up.relu2_rows = max_pairs;
    up.relu2_cap = g.clamp;
    mx::run(up, st);
    mx::Product dn = up;
    dn.relu2_act = nullptr;
    dn.blobs = dn_blobs;
    dn.w_rows = LT;
    dn.w_cols = F;
    dn.act = b.xq_h;
    dn.act_rows = max_pairs;
    dn.ids = nullptr;
    dn.dst_ids = b.dst;
    dn.dst = out;
    dn.ld_dst = LT;
    mx::run(dn, st);
}

void PromptPath::int8_experts(int l, const float* lat, const int32_t* ids, int rows, float* out, cudaStream_t st) {
    const Geometry& g = m_.geo();
    const int NE = g.n_expert, k = g.n_used, LT = g.n_latent, F = g.n_ff_exp;
    for (int r = 0; r < rows; r += (int) kInt8Rows) {
        const int n = (int) std::min<int64_t>(kInt8Rows, rows - r), P = n * k;
        bk::moe_sort(ids + (size_t) r * k, n, k, NE, eb_.sort_scr, eb_.bounds, eb_.tok, eb_.dst, eb_.exp, st);
        mmq::quantize(lat + (size_t) r * LT, eb_.tok, xq_int8_, kTypeMxfp4, LT, LT, P, st);
        mmq::Product up;
        up.type = kTypeMxfp4;
        up.w_rows = F;
        up.w_cols = LT;
        up.n = NE;
        up.w_ptrs = up_ptrs_ + (size_t) l * NE;
        up.xq = xq_int8_;
        up.bounds = eb_.bounds;
        up.ids = iota_;
        up.total_rows = P;
        up.max_rows = n;
        up.dst = h_;
        up.ld_dst = F;
        mmq_->run(up, st);
        relu2(h_, h_, (int64_t) P * F, g.clamp, st);
        mmq::quantize(h_, nullptr, xq_h_, kTypeMxfp4, F, F, P, st);
        mmq::Product dn = up;
        dn.w_rows = LT;
        dn.w_cols = F;
        dn.w_ptrs = dn_ptrs_ + (size_t) l * NE;
        dn.xq = xq_h_;
        dn.ids = eb_.dst;
        dn.dst = out + (size_t) r * k * LT;
        dn.ld_dst = LT;
        mmq_->run(dn, st);
    }
}

void PromptPath::experts(int l, const float* lat, const int32_t* ids, int rows, float* out, cudaStream_t st) {
    const Geometry& g = m_.geo();
    if (selective_) return iq_experts(l, lat, ids, rows, out, st);
    pr_.lat_src = lat;
    if (pr_.active) ids = experts_peer(l, ids, rows, st);   // the second card's pairs go out first and run beside
    const ExpertLayer& layer = m_.pack().experts[(size_t) l];
    const auto* up = reinterpret_cast<const unsigned long long*>(up_ptrs_ + (size_t) l * g.n_expert);
    const bool mx4 = layer.gu_type == kTypeMxfp4 && layer.d_type == kTypeMxfp4;
    const bool int8 = kPreSm89 && !pr_.active;
    if (mx4 && !int8) mx::quantize_tokens(lat, rows, g.n_latent, g.n_latent, xq_lat_, st);
    if (routed_only_) return routed_experts(l, lat, ids, rows, out, st);
    if (staging_) cudaStreamWaitEvent(st, copied_[l % stage_layers_], 0);
    if (mx4 && int8) {
        int8_experts(l, lat, ids, rows, out, st);
    } else if (mx4) {
        const auto* dn = reinterpret_cast<const unsigned long long*>(dn_ptrs_ + (size_t) l * g.n_expert);
        expert_products(g, eb_, up, dn, xq_lat_, rows, ids, rows, (int64_t) rows * g.n_used, out, st);
    } else {
        // The native products use one window of scratch, even for a much longer staged prompt.
        for (int r = 0; r < rows; r += kRows)
            grouped_experts(*w_, g, layer, up, lat + (size_t) r * g.n_latent, ids + (size_t) r * g.n_used,
                            std::min(kRows, rows - r), out + (size_t) r * g.n_used * g.n_latent, st);
    }
    if (staging_ && !hold_) {   // only the last chunk releases the layer's staging
        cudaEventRecord(done_[l % stage_layers_], st);
        if (l + stage_layers_ < g.n_moe) issue(l + stage_layers_);
    }
}

}  // namespace basalt::models::mistral5
