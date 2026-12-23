// tests/kernels/ampere_moe_fp4_test.cu - the Ampere (sm_80/sm_86) Ada NVFP4 (FP16 MMA) MoE fallback: exhaustive UE4M3
// scale decode (bitwise CPU oracle, 256 scale bytes x 16 E2M1 codes), the production packed b0/b1 weight decode
// probe, the 4096x64 MoE product, and the public MoE gate/up, down, group, flat and scatter products against double
// references over the actual A16 conversion, deterministic raw outputs for an A/B `cmp`, and preloaded-product
// microbenchmarks.  Usage: ampere_moe_fp4_test [--check] [--dump FILE] | --bench.  Exit 77 without a matching Ampere device.
#include "basalt/ggml/ggml.h"
#include "basalt/prefill/moe_fp4.hpp"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <sys/stat.h>

// the shared sm_86 MoE decode header (built into the MoE product)
#include "fp4_scale_decode.cuh"

namespace {

namespace fp4 = basalt::prefill::fp4;

std::mutex g_mu;
int g_fail = 0;

void fail(const std::string& s) {
    std::lock_guard<std::mutex> lk(g_mu);
    if (++g_fail <= 40) std::printf("  FAIL %s\n", s.c_str());
}

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "ampere_moe_fp4_test: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}
void sync_ck(const char* what) {
    cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "ampere_moe_fp4_test: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
    e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "ampere_moe_fp4_test: %s (launch): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

// Ordered raw outputs of the deterministic checks, for `cmp logs/A.raw logs/B.raw`.
std::vector<uint8_t> g_dump;
void dump_bytes(const void* p, size_t n) {
    const uint8_t* b = static_cast<const uint8_t*>(p);
    g_dump.insert(g_dump.end(), b, b + n);
}
template <class T> void dump_vec(const std::vector<T>& v) {
    if (!v.empty()) dump_bytes(v.data(), v.size() * sizeof(T));
}

uint32_t f32_bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
float bits_f32(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }

// Exact IEEE float32 -> half (round to nearest even); inputs here are finite and in half's range or below it.
uint16_t f32_to_f16_bits(float f) {
    const uint32_t u = f32_bits(f);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t exp = (u >> 23) & 0xffu;
    const uint32_t man = u & 0x7fffffu;
    if (exp == 0xffu) return (uint16_t) (sign | 0x7c00u | (man ? 0x200u : 0u));
    if (exp == 0u) return (uint16_t) sign;   // float subnormals are far below half's smallest subnormal
    const int e = (int) exp - 127;
    if (e > 15) return (uint16_t) (sign | 0x7c00u);
    if (e >= -14) {
        uint32_t h = ((uint32_t) (e + 15) << 10) | (man >> 13);
        const uint32_t rem = man & 0x1fffu;
        if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
        if ((h & 0x7c00u) >= 0x7c00u) return (uint16_t) (sign | 0x7c00u);
        return (uint16_t) (sign | h);
    }
    if (e < -25) return (uint16_t) sign;
    const int shift = -(e + 1);   // e = -15 .. -25 -> shift 14 .. 24
    const uint32_t sig = man | 0x800000u;
    uint32_t q = sig >> shift;
    const uint32_t rem = sig & ((1u << shift) - 1u);
    const uint32_t half = 1u << (shift - 1);
    if (rem > half || (rem == half && (q & 1u))) ++q;
    if (q >= 0x400u) return (uint16_t) (sign | 0x0400u);
    return (uint16_t) (sign | q);
}

float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu, man = h & 0x3ffu;
    if (exp == 0) {
        if (man == 0) return bits_f32(sign);
        int e = -14;
        while (!(man & 0x400u)) { man <<= 1; --e; }
        man &= 0x3ffu;
        return bits_f32(sign | ((uint32_t) (e + 127) << 23) | (man << 13));
    }
    if (exp == 0x1fu) return bits_f32(sign | 0x7f800000u | (man << 13));
    return bits_f32(sign | ((exp + 112u) << 23) | (man << 13));
}


double e4m3_value(uint8_t b) {
    const int a = b & 0x7f;
    if (a == 0 || a == 0x7f) return 0.0;
    const int e = a >> 3, m = a & 7;
    return e == 0 ? std::ldexp(m / 8.0, -6) : std::ldexp(1.0 + m / 8.0, e - 7);
}
double e2m1_value(int c) {
    static const double mag[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    const double v = mag[c & 7];
    return (c & 8) ? -v : v;
}
// the exact half bits the decoder produces for (E2M1 code, UE4M3 scale byte)
uint16_t expect_decode_half(int code, uint8_t sb) {
    return f32_to_f16_bits((float) (e2m1_value(code) * e4m3_value(sb)));
}
uint16_t expect_scale_half(uint8_t sb) { return f32_to_f16_bits((float) e4m3_value(sb)); }
// one packed half2: lane 0 = lo_code, lane 1 = hi_code, both scaled by the scale byte (bitwise half evidence)
uint32_t expect_packed_pair(int lo_code, int hi_code, uint8_t sb) {
    return (uint32_t) expect_decode_half(lo_code, sb) | ((uint32_t) expect_decode_half(hi_code, sb) << 16);
}

struct Dev {
    void* p = nullptr;
    size_t bytes = 0;
    Dev() = default;
    explicit Dev(size_t n) { alloc(n); }
    void alloc(size_t n) {
        bytes = n;
        if (n) ck(cudaMalloc(&p, n), "cudaMalloc");
    }
    ~Dev() { if (p) cudaFree(p); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    Dev(Dev&& o) noexcept : p(o.p), bytes(o.bytes) { o.p = nullptr; o.bytes = 0; }
    Dev& operator=(Dev&& o) noexcept {
        if (this != &o) {
            if (p) cudaFree(p);
            p = o.p; bytes = o.bytes;
            o.p = nullptr; o.bytes = 0;
        }
        return *this;
    }
    template <class T> T* as() const { return static_cast<T*>(p); }
    // Bounds-checked transfers: abort if the transfer would exceed the allocation's byte size.
    void up(const void* src, size_t n) {
        if (n > bytes) {
            std::fprintf(stderr, "ampere_moe_fp4_test: Dev::up %zu bytes exceeds allocated %zu\n", n, bytes);
            std::abort();
        }
        if (n) ck(cudaMemcpy(p, src, n, cudaMemcpyHostToDevice), "Dev::up");
    }
    void down(void* dst, size_t n) const {
        if (n > bytes) {
            std::fprintf(stderr, "ampere_moe_fp4_test: Dev::down %zu bytes exceeds allocated %zu\n", n, bytes);
            std::abort();
        }
        if (n) ck(cudaMemcpy(dst, p, n, cudaMemcpyDeviceToHost), "Dev::down");
    }
};

template <class T> void up(Dev& d, const std::vector<T>& v) { d.up(v.data(), v.size() * sizeof(T)); }
template <class T> std::vector<T> down(const Dev& d, size_t n) {
    std::vector<T> v(n);
    d.down(v.data(), n * sizeof(T));
    return v;
}


uint64_t fnv1a(const void* p, size_t n, uint64_t h = 1469598103934665603ull) {
    const uint8_t* b = static_cast<const uint8_t*>(p);
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}

// ---------------------------------------------------------------------------------------------------------------
// Exhaustive UE4M3 scale decode: 256 scale bytes x 16 E2M1 codes, both lanes, sign dropped, NaN 0x7F/0xFF as 0
// ---------------------------------------------------------------------------------------------------------------

__global__ void decode_check_kernel(uint32_t* scale_out) {
    const int i = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= 4096) return;
    const int pair = (i * 251 + 17) & 4095;   // a permutation of the 256 scale bytes x 16 E2M1 codes
    const uint32_t sb = (uint32_t) (pair & 255);
    scale_out[i] = basalt::prefill::fp4_scale_f16x2(sb);
}

void decode_checks() {
    Dev dscale(4096 * 4);
    decode_check_kernel<<<16, 256>>>(dscale.as<uint32_t>());
    sync_ck("decode_check_kernel");
    const auto sc = down<uint32_t>(dscale, 4096);
    int bad_scale = 0;
    for (int i = 0; i < 4096; ++i) {
        const int pair = (i * 251 + 17) & 4095;
        const int sb = pair & 255;
        const uint16_t es = expect_scale_half((uint8_t) sb);
        const uint32_t exp_scale = (uint32_t) es | ((uint32_t) es << 16);
        if (sc[(size_t) i] != exp_scale) {
            if (++bad_scale <= 8)
                fail("decode scale sb=" + std::to_string(sb) + " got=" + std::to_string(sc[(size_t) i]) +
                     " want=" + std::to_string(exp_scale));
        }
    }
    if (bad_scale) fail("decode exhaustive: scale mismatches " + std::to_string(bad_scale));
    std::printf("  decode exhaustive 256 x 16 (scale, both lanes, sign dropped, NaN 0x7F/0xFF as 0): %s\n",
                bad_scale ? "FAIL" : "ok");
    dump_vec(sc);
}

// Direct probe of the production MoE pre-MMA packed weight decode (fp4_moe_packed_b0_b1, shared with ada_gemm_kernel):
// all 256 scale bytes x 16 E2M1 codes, repeated nibbles and four-way mixed nibbles, both halves of b0 and b1,
// including signed zeros (-0.0), bitwise against the half oracle.  The end-to-end 4096x64 ada_gemm_kernel<false,false>
// integration test below stays in place on top of this exhaustive decode gate.
__global__ void moe_packed_decode_kernel(uint32_t* same_out, uint32_t* mixed_out) {
    const int i = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= 4096) return;
    const int pair = (i * 251 + 17) & 4095;
    const uint32_t sb = (uint32_t) (pair & 255);
    const uint32_t c = (uint32_t) (pair >> 8);
    const uint32_t scale = basalt::prefill::fp4_moe_scale(sb);
    uint32_t b0, b1;
    const uint32_t raw_same = c * 0x1111u;
    basalt::prefill::fp4_moe_packed_b0_b1((uint16_t) raw_same, scale, b0, b1);
    same_out[(size_t) i * 2 + 0] = b0;
    same_out[(size_t) i * 2 + 1] = b1;
    const uint32_t n1 = 15u - c, n2 = (c + 5u) & 15u, n3 = (c + 11u) & 15u;
    const uint32_t raw_mix = c | (n1 << 4) | (n2 << 8) | (n3 << 12);
    basalt::prefill::fp4_moe_packed_b0_b1((uint16_t) raw_mix, scale, b0, b1);
    mixed_out[(size_t) i * 2 + 0] = b0;
    mixed_out[(size_t) i * 2 + 1] = b1;
}

void moe_packed_decode_checks() {
    Dev dsame(4096 * 2 * 4), dmixed(4096 * 2 * 4);
    moe_packed_decode_kernel<<<16, 256>>>(dsame.as<uint32_t>(), dmixed.as<uint32_t>());
    sync_ck("moe_packed_decode_kernel");
    const auto sm = down<uint32_t>(dsame, 4096 * 2);
    const auto mx = down<uint32_t>(dmixed, 4096 * 2);
    int bad_same = 0, bad_mix = 0, signed_zero_bad = 0, signed_zero_words = 0;
    for (int i = 0; i < 4096; ++i) {
        const int pair = (i * 251 + 17) & 4095;
        const uint32_t sb = (uint32_t) (pair & 255), c = (uint32_t) (pair >> 8);
        const uint32_t exp_same = expect_packed_pair((int) c, (int) c, (uint8_t) sb);
        for (int h = 0; h < 2; ++h) {
            if (sm[(size_t) i * 2 + (size_t) h] != exp_same) {
                if (++bad_same <= 8)
                    fail("moe packed same sb=" + std::to_string(sb) + " code=" + std::to_string(c) + " b" +
                         std::to_string(h) + " got=" + std::to_string(sm[(size_t) i * 2 + (size_t) h]) +
                         " want=" + std::to_string(exp_same));
            }
        }
        const uint32_t n1 = 15u - c, n2 = (c + 5u) & 15u, n3 = (c + 11u) & 15u;
        const uint32_t exp_b0 = expect_packed_pair((int) c, (int) n2, (uint8_t) sb);
        const uint32_t exp_b1 = expect_packed_pair((int) n1, (int) n3, (uint8_t) sb);
        if (mx[(size_t) i * 2 + 0] != exp_b0 || mx[(size_t) i * 2 + 1] != exp_b1) {
            if (++bad_mix <= 8)
                fail("moe packed mixed sb=" + std::to_string(sb) + " code=" + std::to_string(c) +
                     " got=" + std::to_string(mx[(size_t) i * 2 + 0]) + "," + std::to_string(mx[(size_t) i * 2 + 1]) +
                     " want=" + std::to_string(exp_b0) + "," + std::to_string(exp_b1));
        }
        if (c == 8u) {   // every nibble is E2M1 -0.0: both halves of b0 and b1 must stay -0.0 (0x8000)
            if (sm[(size_t) i * 2 + 0] == 0x80008000u) ++signed_zero_words; else ++signed_zero_bad;
            if (sm[(size_t) i * 2 + 1] == 0x80008000u) ++signed_zero_words; else ++signed_zero_bad;
        }
    }
    if (bad_same || bad_mix || signed_zero_bad || signed_zero_words != 2 * 256)
        fail("moe packed b0/b1 decode: same mismatches " + std::to_string(bad_same) + ", mixed " +
             std::to_string(bad_mix) + ", signed-zero words " + std::to_string(signed_zero_words) +
             " bad " + std::to_string(signed_zero_bad));
    std::printf("  moe packed b0/b1 decode 256 x 16 (both halves, mixed, -0.0 words %d): %s\n", signed_zero_words,
                (bad_same || bad_mix || signed_zero_bad || signed_zero_words != 2 * 256) ? "FAIL" : "ok");
    dump_vec(sm);
    dump_vec(mx);
}

// The actual MoE decode (fp4_moe_scale + fp4_moe_packed_b0_b1) through the real kernel, one weight row per pair:
// 4096 rows x K=64, activation all 1.0, so each output is exactly the decoded A16 value.
void moe_exhaustive_decode() {
    constexpr int NROWS = 4096;
    std::vector<uint8_t> blob((size_t) NROWS * 36, 0);
    for (int i = 0; i < NROWS; ++i) {
        const int sb_i = i & 255, c = i >> 8;
        uint8_t* row = blob.data() + (size_t) i * 36;
        row[0] = (uint8_t) sb_i;              // d[0]: the UE4M3 scale of sub-block 0
        row[4] = (uint8_t) (c & 0xf);         // qs[0] low nibble: E2M1 value 0 (all other values are +0)
    }
    Dev dblob(blob.size()); up(dblob, blob);
    std::vector<uint16_t> a16(64, 0x3C00u);
    Dev da16(a16.size() * 2); up(da16, a16);
    std::vector<int32_t> bounds = {0, 1};
    Dev dbounds(bounds.size() * 4); up(dbounds, bounds);
    Dev dtoff(2 * 4);
    fp4::plan(dbounds.as<int32_t>(), 1, dtoff.as<int32_t>(), nullptr);
    sync_ck("moe exhaustive plan");
    Dev dout((size_t) NROWS * 4);
    fp4::Product p;
    p.blob[0] = dblob.as<uint8_t>();
    p.w_off = 0; p.w_rows = NROWS; p.w_cols = 64; p.n = 1;
    p.a4 = da16.as<uint16_t>(); p.gs = nullptr;
    p.bounds = dbounds.as<int32_t>(); p.tile_off = dtoff.as<int32_t>();
    p.dst = dout.as<float>(); p.ld_dst = NROWS; p.max_rows = 1;
    fp4::run(p, nullptr);
    sync_ck("moe exhaustive run");
    const auto out = down<float>(dout, NROWS);
    int bad = 0;
    for (int i = 0; i < NROWS; ++i) {
        const int sb_i = i & 255, c = i >> 8;
        const double v = e2m1_value(c) * e4m3_value((uint8_t) sb_i);
        bool ok;
        if (v == 0.0) {
            ok = out[(size_t) i] == 0.0f;   // sum of zeros is +0 whatever the sign of the zero product
        } else {
            const float expf = (float) v;   // exact: E2M1 x UE4M3 fits float exactly
            ok = f32_bits(out[(size_t) i]) == f32_bits(expf);
        }
        if (!ok && ++bad <= 8)
            fail("moe decode pair sb=" + std::to_string(sb_i) + " code=" + std::to_string(c) + " got=" +
                 std::to_string(out[(size_t) i]) + " want=" + std::to_string(v));
    }
    std::printf("  moe exhaustive decode product (4096 pairs, K=64): %s\n", bad ? "FAIL" : "ok");
    dump_bytes(out.data(), out.size() * 4);
}
// ---------------------------------------------------------------------------------------------------------------
// MoE helpers and K = 256 / 512 / 2048 / 5120 products
// ---------------------------------------------------------------------------------------------------------------

constexpr size_t MOE_ROW_BYTES(int64_t w_cols) { return (size_t) (w_cols / 64) * 36; }

// NVFP4 expert weights in ggml's block layout (4 UE4M3 scales + 32 code bytes per 64 values), full byte range.
std::vector<uint8_t> make_moe_blob(int w_rows, int w_cols, std::mt19937_64& rng, const std::array<float, 4>& tail) {
    const size_t row_bytes = MOE_ROW_BYTES(w_cols);
    std::vector<uint8_t> b((size_t) w_rows * row_bytes + 16, 0);
    for (int r = 0; r < w_rows; ++r) {
        for (int kt = 0; kt < w_cols / 64; ++kt) {
            uint8_t* blk = b.data() + (size_t) r * row_bytes + (size_t) kt * 36;
            for (int s = 0; s < 4; ++s) {
                const uint64_t m = rng();
                const unsigned low = (unsigned) (m & 0xffu);
                uint8_t sb;
                if (low == 0) sb = 0x7F;
                else if (low == 1) sb = 0xFF;
                else if (low == 2) sb = 0x80;
                else sb = (uint8_t) (m >> 8);
                blk[s] = sb;
            }
            for (int q = 4; q < 36; ++q) blk[q] = (uint8_t) (rng() & 0xffu);
        }
    }
    std::memcpy(b.data() + (size_t) w_rows * row_bytes, tail.data(), 16);
    return b;
}

// Realistic-magnitude NVFP4 weights through ggml's reference quantizer (small values stay in FP16's range).
std::vector<uint8_t> make_moe_blob_moderate(int w_rows, int w_cols, std::mt19937_64& rng,
                                            const std::array<float, 4>& tail, float sigma) {
    const size_t row_bytes = MOE_ROW_BYTES(w_cols);
    std::vector<uint8_t> b((size_t) w_rows * row_bytes + 16, 0);
    const auto* tr = ggml_get_type_traits(GGML_TYPE_NVFP4);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> row((size_t) w_cols);
    for (int r = 0; r < w_rows; ++r) {
        for (int c = 0; c < w_cols; ++c) row[(size_t) c] = nd(rng) * sigma;
        tr->from_float_ref(row.data(), b.data() + (size_t) r * row_bytes, w_cols);
    }
    std::memcpy(b.data() + (size_t) w_rows * row_bytes, tail.data(), 16);
    return b;
}

// ggml's NVFP4 row decoder over a matrix (the oracle's independent read of the block format).
std::vector<float> decode_moe_rows(const uint8_t* base, int w_rows, int w_cols, size_t row_stride_bytes = 0,
                                   size_t start = 0) {
    const size_t row_bytes = row_stride_bytes ? row_stride_bytes : MOE_ROW_BYTES(w_cols);
    const auto* tr = ggml_get_type_traits(GGML_TYPE_NVFP4);
    std::vector<float> w((size_t) w_rows * (size_t) w_cols);
    for (int r = 0; r < w_rows; ++r)
        tr->to_float(base + start + (size_t) r * row_bytes, w.data() + (size_t) r * (size_t) w_cols, w_cols);
    return w;
}

// the MoE quantizers on the CPU: per-row FP32 -> FP16 with the extreme rows (amax > 1024 or 0 < amax < 1e-3) scaled
// by 1/amax and their token scale set to amax, everything else scale 1; bitwise with f32_to_f16_rows_kernel.
struct QRows {
    std::vector<uint16_t> h;
    std::vector<float> gs;
};
QRows cpu_quantize_rows(const std::vector<float>& x, const int32_t* ids, int64_t rows, int64_t cols, int64_t ld,
                        bool with_gs) {
    QRows q;
    q.h.resize((size_t) rows * (size_t) cols);
    if (with_gs) q.gs.resize((size_t) rows);
    for (int64_t r = 0; r < rows; ++r) {
        const int64_t sr = ids ? (int64_t) ids[(size_t) r] : r;
        const float* row = x.data() + (size_t) sr * (size_t) ld;
        float amax = 0.0f;
        for (int64_t c = 0; c < cols; ++c) amax = std::max(amax, std::fabs(row[c]));
        const bool extreme = with_gs && (amax > 1024.0f || (amax > 0.0f && amax < 1e-3f));
        const float g = extreme ? amax : 1.0f;
        const float raw_inv = extreme ? 1.0f / g : 1.0f;
        const float inv = std::isfinite(raw_inv) ? raw_inv : 0.0f;
        if (with_gs) q.gs[(size_t) r] = g;
        for (int64_t c = 0; c < cols; ++c)
            q.h[(size_t) r * (size_t) cols + (size_t) c] = f32_to_f16_bits(row[c] * inv);
    }
    return q;
}

bool compare_q16(const QRows& q, const std::vector<uint16_t>& h, const std::vector<float>& gs, bool with_gs,
                 const std::string& tag) {
    bool ok = q.h.size() == h.size() && (h.empty() || std::memcmp(q.h.data(), h.data(), h.size() * 2) == 0);
    if (!ok) fail(tag + ": fp16 planes differ from the CPU oracle");
    if (with_gs) {
        bool gok = q.gs.size() == gs.size();
        for (size_t i = 0; gok && i < q.gs.size(); ++i) gok = f32_bits(q.gs[i]) == f32_bits(gs[i]);
        if (!gok) fail(tag + ": token scales differ from the CPU oracle");
        ok = ok && gok;
    }
    return ok;
}

// A row of zeros and signed magnitudes in [lo, hi]: every nonzero value is normal in FP16 unscaled and after
// scaling (no reliance on tensor-core subnormal behaviour, which PTX leaves unspecified).
void fill_controlled(float* row, int64_t n, std::mt19937_64& rng, float lo, float hi) {
    std::uniform_real_distribution<float> frac(0.0f, 1.0f);
    for (int64_t k = 0; k < n; ++k) {
        if ((rng() & 7u) == 0u) {
            row[k] = 0.0f;
            continue;
        }
        const float mag = lo + (hi - lo) * frac(rng);
        row[k] = (rng() & 1u) ? mag : -mag;
    }
}

// One gate/up or down product's row of dots against the decoded fp16 activations and weights (double).
struct DotRef {
    double sum = 0.0, abs = 0.0;
};
DotRef dot_f16_weight(const uint16_t* act, int64_t n, const float* w) {
    DotRef r;
    for (int64_t k = 0; k < n; ++k) {
        const double v = (double) w[k] * (double) f16_to_f32(act[k]);
        r.sum += v;
        r.abs += std::fabs(v);
    }
    return r;
}

void moe_k_checks() {
    const int64_t FF = 128;
    const int64_t T = 8;
    std::printf("moe K checks: K=256/512/2048/5120 gate/up gather + down non-gather, extremes, tails, f16 down\n");
    for (int64_t K : {256, 512, 2048, 5120}) {
        std::mt19937_64 rng(0x900D0000ull + (uint64_t) K);
        std::vector<float> x((size_t) T * (size_t) K, 0.0f);
        fill_controlled(x.data() + 1 * K, K, rng, 0.1f, 0.5f);
        x[1 * K + 3] = 1024.0f;                                            // exactly 1024: not extreme
        fill_controlled(x.data() + 2 * K, K, rng, 200.0f, 900.0f);
        x[2 * K + 5] = std::nextafter(1024.0f, INFINITY);                   // just above 1024: extreme
        fill_controlled(x.data() + 3 * K, K, rng, 1e-4f, 4.5e-4f);
        x[3 * K + 7] = 5e-4f;                                              // below 1e-3: extreme
        fill_controlled(x.data() + 4 * K, K, rng, 1e-4f, 5e-4f);
        x[4 * K + 9] = 1e-3f;                                              // exactly 1e-3: not extreme
        fill_controlled(x.data() + 5 * K, K, rng, 1e-4f, 5e-4f);
        x[5 * K + 11] = std::nextafter(1e-3f, 0.0f);                       // just below 1e-3: extreme
        for (int64_t k = 0; k < K; ++k) x[6 * K + k] = (k & 1) ? -1.0f : 1.0f;   // cancellation row
        fill_controlled(x.data() + 7 * K, K, rng, 0.1f, 1.0f);
        x[7 * K + 20] = 100.0f;

        Dev dx(x.size() * 4); up(dx, x);
        Dev da4x((size_t) T * (size_t) K * 2), dgsx((size_t) T * 4);
        fp4::quantize_tokens(dx.as<float>(), T, K, K, da4x.p, dgsx.as<float>(), nullptr);
        sync_ck("moe K quantize_tokens");
        const QRows q = cpu_quantize_rows(x, nullptr, T, K, K, true);
        const auto hx = down<uint16_t>(da4x, (size_t) T * (size_t) K);
        const auto gsx = down<float>(dgsx, (size_t) T);
        bool ok = compare_q16(q, hx, gsx, true, "moe K=" + std::to_string(K) + " quantize_tokens");
        dump_vec(hx);
        dump_vec(gsx);

        std::array<float, 4> tg0 = {0.37f, 0.71f, 0.53f, 0.0f};
        std::array<float, 4> tg2 = {0.41f, 0.29f, 0.67f, 0.0f};
        std::vector<uint8_t> gb0 = make_moe_blob((int) (2 * FF), (int) K, rng, tg0);
        std::vector<uint8_t> gb2 = make_moe_blob((int) (2 * FF), (int) K, rng, tg2);
        const size_t row_bytes_g = MOE_ROW_BYTES(K);
        const size_t tail_off_g = (size_t) (2 * FF) * row_bytes_g;
        if (K == 256) {   // expert 0 gate row 0 all +1.0 (code 2, scale 1.0): exact cancellation on the alternating row
            for (int kt = 0; kt < (int) (K / 64); ++kt) {
                uint8_t* blk = gb0.data() + (size_t) kt * 36;
                for (int s = 0; s < 4; ++s) blk[s] = 0x38;
                for (int qx = 4; qx < 36; ++qx) blk[qx] = 0x22;
            }
        }
        Dev dgb0(gb0.size()), dgb2(gb2.size());
        up(dgb0, gb0);
        up(dgb2, gb2);

        const std::vector<int32_t> bounds = {0, 4, 4, 8};
        const std::vector<int32_t> ids = {6, 1, 2, 0, 3, 4, 5, 7};
        Dev dbounds(bounds.size() * 4); up(dbounds, bounds);
        Dev dids(ids.size() * 4); up(dids, ids);
        Dev dtoff(4 * 4);
        fp4::plan(dbounds.as<int32_t>(), 3, dtoff.as<int32_t>(), nullptr);
        sync_ck("moe K plan");

        Dev dH((size_t) T * (size_t) FF * 4);
        fp4::Product gu;
        gu.blob[0] = dgb0.as<uint8_t>(); gu.blob[1] = dgb0.as<uint8_t>(); gu.blob[2] = dgb2.as<uint8_t>();
        gu.w_off = 0; gu.w_rows = 2 * FF; gu.w_cols = K; gu.n = 3;
        gu.a4 = da4x.p; gu.gs = dgsx.as<float>(); gu.bounds = dbounds.as<int32_t>(); gu.tile_off = dtoff.as<int32_t>();
        gu.ids = dids.as<int32_t>(); gu.tokens = T; gu.swiglu = true; gu.tail_off = tail_off_g;
        gu.dst = dH.as<float>(); gu.ld_dst = FF; gu.max_rows = 4;
        fp4::run(gu, nullptr);
        sync_ck("moe K gate/up");
        const auto H = down<float>(dH, (size_t) T * (size_t) FF);

        const auto wg0 = decode_moe_rows(gb0.data(), (int) (2 * FF), (int) K);
        const auto wg2 = decode_moe_rows(gb2.data(), (int) (2 * FF), (int) K);
        std::vector<double> Href((size_t) T * (size_t) FF, 0.0);
        bool h_ok = true;
        double h_err2 = 0.0, h_ref2 = 0.0, h_worst = 0.0;
        for (int r = 0; r < T; ++r) {
            const bool e2 = r >= 4;
            const std::vector<float>& wgm = e2 ? wg2 : wg0;
            const std::array<float, 4>& tl = e2 ? tg2 : tg0;
            const uint16_t* ar = q.h.data() + (size_t) ids[(size_t) r] * (size_t) K;
            const double gscale = (double) q.gs[(size_t) ids[(size_t) r]];
            for (int f = 0; f < FF; ++f) {
                DotRef dg = dot_f16_weight(ar, K, wgm.data() + (size_t) f * (size_t) K);
                DotRef du = dot_f16_weight(ar, K, wgm.data() + (size_t) (FF + f) * (size_t) K);
                const double g0 = dg.sum * gscale, u0 = du.sum * gscale;
                const double gg = g0 * (double) tl[0], uu = u0 * (double) tl[1];
                const double sil = gg / (1.0 + std::exp(-gg));
                const double ref = sil * uu * (double) tl[2];
                Href[(size_t) r * FF + f] = ref;
                const double dev = (double) H[(size_t) r * FF + f];
                if (!std::isfinite(H[(size_t) r * FF + f])) {
                    h_ok = false;
                    continue;
                }
                const double dgo = 5e-4 * dg.abs * gscale * std::fabs((double) tl[0]) + 1e-5 * std::fabs(gg) + 1e-9;
                const double duo = 5e-4 * du.abs * gscale * std::fabs((double) tl[1]) + 1e-5 * std::fabs(uu) + 1e-9;
                const double tol = 1.3 * std::fabs(uu) * std::fabs((double) tl[2]) * dgo +
                                   1.3 * std::fabs(sil) * std::fabs((double) tl[2]) * duo +
                                   5e-5 * std::fabs(ref) + 1e-8;
                const double d = std::fabs(dev - ref);
                h_err2 += d * d;
                h_ref2 += ref * ref;
                h_worst = std::max(h_worst, d / tol);
                if (d > tol) h_ok = false;
            }
        }
        const double hrms = h_ref2 > 0 ? std::sqrt(h_err2 / h_ref2) : 0.0;
        h_ok = h_ok && hrms <= 1e-4;
        if (!h_ok)
            fail("moe K=" + std::to_string(K) + " gate/up H vs double oracle (worst/tol " + std::to_string(h_worst) +
                 ", rms " + std::to_string(hrms) + ")");
        if (K == 256 && H[0] != 0.0f)
            fail("moe K=256 cancellation row gate=0 H[0][0] = " + std::to_string(H[0]) + " (want 0)");
        if (!ok) h_ok = false;
        std::printf("  moe K=%lld gate/up gather (8 rows, 3 experts, 1 empty, tails, extremes): H %s\n", (long long) K,
                    h_ok ? "ok" : "FAIL");
        dump_vec(H);

        std::array<float, 4> td = {0.0f, 0.0f, 0.0f, 0.0f};
        std::vector<uint8_t> db0 = make_moe_blob(256, (int) K, rng, td);
        std::vector<uint8_t> db2 = make_moe_blob(256, (int) K, rng, td);
        Dev ddb0(db0.size()), ddb2(db2.size());
        up(ddb0, db0);
        up(ddb2, db2);
        Dev dD((size_t) T * 256 * 4);
        fp4::Product dn;
        dn.blob[0] = ddb0.as<uint8_t>(); dn.blob[1] = ddb0.as<uint8_t>(); dn.blob[2] = ddb2.as<uint8_t>();
        dn.w_off = 0; dn.w_rows = 256; dn.w_cols = K; dn.n = 3;
        dn.a4 = da4x.p; dn.gs = dgsx.as<float>(); dn.bounds = dbounds.as<int32_t>(); dn.tile_off = dtoff.as<int32_t>();
        dn.ids = nullptr; dn.tokens = T; dn.swiglu = false; dn.dst = dD.as<float>(); dn.ld_dst = 256; dn.max_rows = 4;
        fp4::run(dn, nullptr);
        sync_ck("moe K down");
        const auto D = down<float>(dD, (size_t) T * 256);

        const auto wd0 = decode_moe_rows(db0.data(), 256, (int) K);
        const auto wd2 = decode_moe_rows(db2.data(), 256, (int) K);
        bool d_ok = true;
        for (int r = 0; r < T; ++r) {
            const std::vector<float>& wdm = r < 4 ? wd0 : wd2;
            const uint16_t* ar = q.h.data() + (size_t) r * (size_t) K;
            const double gsc = (double) q.gs[(size_t) r];
            for (int n = 0; n < 256; ++n) {
                const DotRef dr = dot_f16_weight(ar, K, wdm.data() + (size_t) n * (size_t) K);
                const double ref = dr.sum * gsc;
                const double tol = 5e-4 * dr.abs * gsc + 5e-5 * std::fabs(ref) + 1e-8;
                const float dv = D[(size_t) r * 256 + n];
                if (!std::isfinite(dv) || std::fabs((double) dv - ref) > tol) {
                    d_ok = false;
                    if (d_ok) fail("moe K=" + std::to_string(K) + " down row " + std::to_string(r));
                }
            }
        }
        if (!d_ok) fail("moe K=" + std::to_string(K) + " down vs double oracle");

        // direct half down: the dst_f16 rows are the FP32 rows rounded to half, bitwise
        Dev dD16((size_t) T * 256 * 2);
        fp4::Product dn16 = dn;
        dn16.dst = nullptr;
        dn16.dst_f16 = dD16.as<uint16_t>();
        fp4::run(dn16, nullptr);
        sync_ck("moe K down f16");
        const auto D16 = down<uint16_t>(dD16, (size_t) T * 256);
        bool d16_ok = true;
        size_t d16_overflow = 0, d16_unexpected = 0;
        for (size_t i = 0; i < D.size(); ++i) {
            if (!std::isfinite(D[i])) {
                ++d16_unexpected;
                d16_ok = false;
                continue;
            }
            const uint16_t exp = f32_to_f16_bits(D[i]);
            if ((exp & 0x7c00u) == 0x7c00u) ++d16_overflow;   // finite FP32 beyond half range rounds to +/-inf
            if (D16[i] != exp) {
                if (++d16_unexpected <= 8)
                    fail("moe K=" + std::to_string(K) + " dst_f16 row " + std::to_string(i / 256) + " col " +
                         std::to_string(i % 256) + " got=" + std::to_string(D16[i]) + " want=" + std::to_string(exp));
                d16_ok = false;
            }
        }
        if (!d16_ok)
            fail("moe K=" + std::to_string(K) + " dst_f16 differs from the FP32 rows rounded (unexpected " +
                 std::to_string(d16_unexpected) + ")");
        std::printf("  moe K=%lld down non-gather (256 cols, extremes gs, f16 bitwise, expected f16 overflow %zu, "
                    "unexpected nonfinites/mismatches %zu): %s\n", (long long) K, d16_overflow, d16_unexpected,
                    (d_ok && d16_ok) ? "ok" : "FAIL");
        dump_vec(D);
        dump_vec(D16);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// MoE Group (run_group / run_experts) and flat base/blobs scatter paths
// ---------------------------------------------------------------------------------------------------------------

struct MoeLayer {
    int64_t N = 512, FF = 128;
    int E = 6, T = 8;
    int64_t rows = 16;
    std::vector<int32_t> bounds;
    std::vector<int32_t> ids;
    std::vector<uint8_t> blobs;
    size_t stride = 0, gate_row = 0, down_row = 0, down_off = 0, tail_off = 0;
    std::vector<std::array<float, 4>> tails;
    std::vector<float> x;
};

MoeLayer make_moe_layer() {
    MoeLayer L;
    const int cnt[6] = {0, 5, 0, 4, 7, 0};
    L.bounds.assign(7, 0);
    for (int e = 0; e < 6; ++e) L.bounds[(size_t) e + 1] = L.bounds[(size_t) e] + cnt[e];
    L.rows = L.bounds[(size_t) L.E];
    L.ids.resize((size_t) L.rows);
    for (int64_t r = 0; r < L.rows; ++r) L.ids[(size_t) r] = (int32_t) ((r * 5 + 3) % L.T);
    L.gate_row = (size_t) (L.N / 64) * 36;
    L.down_row = (size_t) (L.FF / 64) * 36;
    L.down_off = (size_t) (2 * L.FF) * L.gate_row;
    L.tail_off = L.down_off + (size_t) L.N * L.down_row;
    L.stride = (L.tail_off + 16 + 255) / 256 * 256;
    L.blobs.assign((size_t) L.E * L.stride, 0);
    std::mt19937_64 rng(0xB0B0F00Dull);
    std::uniform_real_distribution<float> ts(0.004f, 0.03f);
    for (int e = 0; e < L.E; ++e) {
        std::array<float, 4> tl = {ts(rng), ts(rng), ts(rng), 0.0f};
        L.tails.push_back(tl);
        const auto gb = make_moe_blob_moderate(2 * (int) L.FF, (int) L.N, rng, tl, 0.02f);
        const auto db = make_moe_blob_moderate((int) L.N, (int) L.FF, rng, tl, 0.02f);
        uint8_t* dst = L.blobs.data() + (size_t) e * L.stride;
        std::memcpy(dst, gb.data(), (size_t) (2 * L.FF) * L.gate_row);
        std::memcpy(dst + L.down_off, db.data(), (size_t) L.N * L.down_row);
        std::memcpy(dst + L.tail_off, tl.data(), 16);
    }
    L.x.assign((size_t) L.T * (size_t) L.N, 0.0f);
    std::mt19937_64 xrng(0xC0FFEE11ull);
    fill_controlled(L.x.data() + (size_t) 1 * L.N, L.N, xrng, 0.1f, 1.0f);
    fill_controlled(L.x.data() + (size_t) 2 * L.N, L.N, xrng, 0.1f, 0.5f);
    L.x[(size_t) 2 * L.N + 3] = 1024.0f;
    fill_controlled(L.x.data() + (size_t) 3 * L.N, L.N, xrng, 200.0f, 900.0f);
    L.x[(size_t) 3 * L.N + 5] = std::nextafter(1024.0f, INFINITY);
    fill_controlled(L.x.data() + (size_t) 4 * L.N, L.N, xrng, 1e-4f, 4.5e-4f);
    L.x[(size_t) 4 * L.N + 7] = 5e-4f;
    fill_controlled(L.x.data() + (size_t) 5 * L.N, L.N, xrng, 1e-4f, 5e-4f);
    L.x[(size_t) 5 * L.N + 9] = 1e-3f;
    fill_controlled(L.x.data() + (size_t) 6 * L.N, L.N, xrng, 1e-4f, 5e-4f);
    L.x[(size_t) 6 * L.N + 11] = std::nextafter(1e-3f, 0.0f);
    for (int64_t c = 0; c < L.N; ++c) L.x[(size_t) 7 * L.N + (size_t) c] = (c & 1) ? -1.0f : 1.0f;
    return L;
}

bool guard_clear(const void* p, size_t from, size_t to, uint8_t sentinel, const std::string& tag) {
    if (to <= from) return true;
    std::vector<uint8_t> v(to - from);
    ck(cudaMemcpy(v.data(), static_cast<const uint8_t*>(p) + from, v.size(), cudaMemcpyDeviceToHost), "guard download");
    for (uint8_t c : v)
        if (c != sentinel) {
            fail(tag + ": guard bytes written");
            return false;
        }
    return true;
}

void moe_group_and_flat_checks() {
    const MoeLayer L = make_moe_layer();
    const int64_t rows = L.rows;
    const size_t guard_rows = 16;

    Dev dx(L.x.size() * 4); up(dx, L.x);
    Dev dblobs(L.blobs.size()); up(dblobs, L.blobs);
    Dev da4x((size_t) L.T * (size_t) L.N * 2), dgsx((size_t) L.T * 4);
    fp4::quantize_tokens(dx.as<float>(), L.T, L.N, L.N, da4x.p, dgsx.as<float>(), nullptr);
    sync_ck("moe layer quantize_tokens");
    const QRows q = cpu_quantize_rows(L.x, nullptr, L.T, L.N, L.N, true);
    const auto hx = down<uint16_t>(da4x, (size_t) L.T * (size_t) L.N);
    const auto gsx = down<float>(dgsx, (size_t) L.T);
    bool ok = compare_q16(q, hx, gsx, true, "moe layer quantize_tokens");
    dump_vec(hx);
    dump_vec(gsx);

    Dev dbounds(L.bounds.size() * 4); up(dbounds, L.bounds);
    Dev dids(L.ids.size() * 4); up(dids, L.ids);

    std::vector<int32_t> tile_exp((size_t) L.E + 1, 0), blk_exp((size_t) L.E + 1, 0);
    for (int e = 0; e < L.E; ++e) {
        const int64_t cnt = L.bounds[(size_t) e + 1] - L.bounds[(size_t) e];
        tile_exp[(size_t) e + 1] = tile_exp[(size_t) e] + (int32_t) ((cnt + 63) / 64);
        blk_exp[(size_t) e + 1] = blk_exp[(size_t) e] + (int32_t) ((cnt + 127) / 128);
    }
    Dev dtoff_plan(((size_t) L.E + 1) * 4), dtoff_blocks(2 * ((size_t) L.E + 1) * 4),
        dblk_off(((size_t) L.E + 1) * 4);
    fp4::plan(dbounds.as<int32_t>(), L.E, dtoff_plan.as<int32_t>(), nullptr);
    fp4::plan_blocks(dbounds.as<int32_t>(), L.E, dtoff_blocks.as<int32_t>(), dblk_off.as<int32_t>(), nullptr, nullptr);
    Dev drel5(5 * 4);
    fp4::rebase(dbounds.as<int32_t>() + 2, 4, drel5.as<int32_t>(), nullptr);
    sync_ck("moe plan/plan_blocks/rebase");
    bool plan_ok = down<int32_t>(dtoff_plan, (size_t) L.E + 1) == tile_exp &&
                   down<int32_t>(dtoff_blocks, (size_t) L.E + 1) == tile_exp &&
                   down<int32_t>(dblk_off, (size_t) L.E + 1) == blk_exp;
    {
        const auto rel = down<int32_t>(drel5, 5);
        for (int i = 0; i <= 4; ++i) plan_ok &= rel[(size_t) i] == L.bounds[(size_t) i + 2] - L.bounds[2];
    }
    if (!plan_ok) fail("moe plan/plan_blocks/rebase differ from the CPU counts");
    std::printf("  moe plan / plan_blocks / rebase: %s\n", plan_ok ? "ok" : "FAIL");

    // ---- Group (run_group) ----
    Dev dh((size_t) (rows + guard_rows) * (size_t) L.FF * 4);
    Dev da4h((size_t) rows * (size_t) L.FF * 2 + 4096);
    Dev dgsh((size_t) fp4::scale_count(rows, L.E) * 4 + 4096);
    Dev ddm((size_t) (rows + guard_rows) * (size_t) L.N * 4);
    Dev dtoh(2 * (fp4::kMaxExperts + 1) * 4);
    fp4::Group g;
    g.n = L.E;
    for (int e = 0; e < L.E; ++e) g.blob[e] = dblobs.as<uint8_t>() + (size_t) e * L.stride;
    g.bounds_host = L.bounds.data();
    g.bounds_dev = dbounds.as<int32_t>();
    g.ids = dids.as<int32_t>();
    g.a4x = da4x.p; g.gsx = dgsx.as<float>(); g.tokens = L.T;
    g.down_off = L.down_off; g.tail_off = L.tail_off;
    g.h = dh.as<float>(); g.dm = ddm.as<float>();
    g.a4h = da4h.p; g.gsh = dgsh.as<float>();
    g.toh = dtoh.as<int32_t>(); g.rel = dtoh.as<int32_t>() + (fp4::kMaxExperts + 1);
    g.n_embd = (int) L.N; g.ff = (int) L.FF;

    auto expected_runs = [&](int64_t cap) {
        int runs = 0;
        for (int i0 = 0; i0 < L.E;) {
            int n = 1;
            int64_t r = L.bounds[(size_t) i0 + 1] - L.bounds[(size_t) i0];
            while (i0 + n < L.E && r + (L.bounds[(size_t) i0 + n + 1] - L.bounds[(size_t) i0 + n]) <= cap) {
                r += L.bounds[(size_t) i0 + n + 1] - L.bounds[(size_t) i0 + n];
                ++n;
            }
            ++runs;
            i0 += n;
        }
        return runs;
    };

    std::vector<float> dm_ref;
    std::vector<uint16_t> h_ref16;
    const std::vector<int64_t> caps = {(int64_t) 1 << 40, 8, 4, 12, 1};
    bool split_ok = true;
    for (int64_t cap : caps) {
        ck(cudaMemset(dh.p, 0xCD, dh.bytes), "memset h");
        ck(cudaMemset(da4h.p, 0xCD, da4h.bytes), "memset a4h");
        ck(cudaMemset(dgsh.p, 0xCD, dgsh.bytes), "memset gsh");
        ck(cudaMemset(ddm.p, 0xCD, ddm.bytes), "memset dm");
        const int runs = fp4::run_group(g, cap, nullptr);
        sync_ck("moe group run_group");
        const bool runs_ok = runs == expected_runs(cap);
        bool guards = guard_clear(dh.p, (size_t) rows * (size_t) L.FF * 4, dh.bytes, 0xCD, "group h") &&
                      guard_clear(da4h.p, (size_t) rows * (size_t) L.FF * 2, da4h.bytes, 0xCD, "group a4h") &&
                      guard_clear(dgsh.p, (size_t) rows * 4, dgsh.bytes, 0xCD, "group gsh") &&
                      guard_clear(ddm.p, (size_t) rows * (size_t) L.N * 4, ddm.bytes, 0xCD, "group dm");
        auto dm = down<float>(ddm, (size_t) rows * (size_t) L.N);
        bool same = true;
        if (dm_ref.empty()) {
            dm_ref = dm;
            // the Ada run_experts gate/up writes H directly as FP16 rows into a4h (no float H / gsh step)
            h_ref16 = down<uint16_t>(da4h, (size_t) rows * (size_t) L.FF);
        } else {
            same = std::memcmp(dm.data(), dm_ref.data(), dm.size() * 4) == 0;
        }
        if (!runs_ok) fail("moe group cap=" + std::to_string(cap) + " runs " + std::to_string(runs) + " want " +
                           std::to_string(expected_runs(cap)));
        if (!same) fail("moe group cap=" + std::to_string(cap) + " dm differs from the unsplit run");
        if (!guards) fail("moe group cap=" + std::to_string(cap) + " guard bytes written");
        split_ok = split_ok && runs_ok && same && guards;
    }
    if (!split_ok) ok = false;
    std::printf("  moe group (empty experts, split caps, guards): %s\n", split_ok ? "ok" : "FAIL");

    // group H oracle: the gate/up SwiGLU in FP16, vs a double reference (the device rounds the float32 epilogue once)
    std::vector<std::vector<float>> wg_e((size_t) L.E), wd_e((size_t) L.E);
    for (int e = 0; e < L.E; ++e) {
        const uint8_t* base = L.blobs.data() + (size_t) e * L.stride;
        wg_e[(size_t) e] = decode_moe_rows(base, 2 * (int) L.FF, (int) L.N);
        wd_e[(size_t) e] = decode_moe_rows(base + L.down_off, (int) L.N, (int) L.FF);
    }
    auto expert_of = [&](int64_t r) {
        for (int e = 0; e < L.E; ++e)
            if (r >= L.bounds[(size_t) e] && r < L.bounds[(size_t) e + 1]) return e;
        return 0;
    };
    bool h_ok = true;
    double h_worst = 0.0, h_err2 = 0.0, h_ref2 = 0.0;
    for (int64_t r = 0; r < rows; ++r) {
        const int e = expert_of(r);
        const int t = L.ids[(size_t) r];
        const uint16_t* ar = q.h.data() + (size_t) t * (size_t) L.N;
        const double gscale = (double) q.gs[(size_t) t];
        const auto& tl = L.tails[(size_t) e];
        const auto& wgm = wg_e[(size_t) e];
        for (int f = 0; f < L.FF; ++f) {
            const DotRef dg = dot_f16_weight(ar, L.N, wgm.data() + (size_t) f * (size_t) L.N);
            const DotRef du = dot_f16_weight(ar, L.N, wgm.data() + (size_t) (L.FF + f) * (size_t) L.N);
            const double g0 = dg.sum * gscale, u0 = du.sum * gscale;
            const double gg = g0 * (double) tl[0], uu = u0 * (double) tl[1];
            const double sil = gg / (1.0 + std::exp(-gg));
            const double ref = sil * uu * (double) tl[2];
            const uint16_t hb = h_ref16[(size_t) r * L.FF + (size_t) f];
            const double dev = (double) f16_to_f32(hb);
            if ((hb & 0x7c00u) == 0x7c00u) {   // inf/NaN half
                h_ok = false;
                continue;
            }
            const double dgo = 5e-4 * dg.abs * gscale * std::fabs((double) tl[0]) + 1e-5 * std::fabs(gg) + 1e-9;
            const double duo = 5e-4 * du.abs * gscale * std::fabs((double) tl[1]) + 1e-5 * std::fabs(uu) + 1e-9;
            const double base = 1.1 * (1.3 * std::fabs(uu) * std::fabs((double) tl[2]) * dgo +
                                       1.3 * std::fabs(sil) * std::fabs((double) tl[2]) * duo +
                                       5e-5 * std::fabs(ref) + 1e-8);
            // the FP16 output's own half-ulp (relative <= 2^-11 for normals); hardware F16 RN
            const double tol = base + 8e-4 * std::fabs(ref) + 1e-7;
            const double d = std::fabs(dev - ref);
            h_worst = std::max(h_worst, d / tol);
            h_err2 += d * d;
            h_ref2 += ref * ref;
            if (d > tol) h_ok = false;
        }
    }
    const double hrms = h_ref2 > 0 ? std::sqrt(h_err2 / h_ref2) : 0.0;
    h_ok = h_ok && hrms <= 1e-3;
    if (!h_ok)
        fail("moe group H vs double oracle (worst/tol " + std::to_string(h_worst) + ", rms " + std::to_string(hrms) + ")");
    std::printf("  moe group H (FP16) vs double oracle: %s (worst/tol %.3g, rms %.3e)\n", h_ok ? "ok" : "FAIL",
                h_worst, hrms);
    ok = ok && h_ok;

    // group down oracle: the actual FP16 H rows (the A16 conversion) through the down weights in double
    bool d_ok = true;
    for (int64_t r = 0; r < rows; ++r) {
        const int e = expert_of(r);
        const auto& wdm = wd_e[(size_t) e];
        const uint16_t* ar = h_ref16.data() + (size_t) r * (size_t) L.FF;
        for (int n = 0; n < L.N; ++n) {
            const DotRef dr = dot_f16_weight(ar, L.FF, wdm.data() + (size_t) n * (size_t) L.FF);
            const double ref = dr.sum;   // dn.gs is nullptr on the Ada group path
            const double tol = 5e-4 * dr.abs + 5e-5 * std::fabs(ref) + 1e-8;
            const float dv = dm_ref[(size_t) r * L.N + (size_t) n];
            if (!std::isfinite(dv) || std::fabs((double) dv - ref) > tol) {
                d_ok = false;
                break;
            }
        }
    }
    if (!d_ok) fail("moe group down output vs double oracle");
    std::printf("  moe group down vs double oracle (actual FP16 H rows): %s\n", d_ok ? "ok" : "FAIL");
    ok = ok && d_ok;

    // ---- flat base/blobs + blk_off + scatter ----
    Dev dptrs((size_t) L.E * 8);
    {
        std::vector<unsigned long long> ptrs((size_t) L.E);
        for (int e = 0; e < L.E; ++e)
            ptrs[(size_t) e] = (unsigned long long) (uintptr_t) (dblobs.as<uint8_t>() + (size_t) e * L.stride);
        up(dptrs, ptrs);
    }
    const int64_t blocks = fp4::max_blocks(rows, L.E);
    Dev dHflat((size_t) rows * (size_t) L.FF * 4), dHflat2((size_t) rows * (size_t) L.FF * 4);
    Dev dHflat16((size_t) rows * (size_t) L.FF * 2);
    auto make_gu = [&](bool use_ptrs) {
        fp4::Product p;
        p.n = L.E;
        if (use_ptrs) p.blobs = dptrs.as<unsigned long long>();
        else {
            p.base = dblobs.as<uint8_t>();
            p.stride = L.stride;
        }
        p.w_off = 0; p.w_rows = 2 * L.FF; p.w_cols = L.N;
        p.a4 = da4x.p; p.gs = dgsx.as<float>();
        p.bounds = dbounds.as<int32_t>(); p.blk_off = dblk_off.as<int32_t>(); p.blocks = blocks;
        p.ids = dids.as<int32_t>(); p.tokens = L.T; p.swiglu = true; p.tail_off = L.tail_off;
        p.ld_dst = L.FF; p.max_rows = 7;
        return p;
    };
    {
        fp4::Product p = make_gu(false);
        p.dst = dHflat.as<float>();
        fp4::run(p, nullptr);
        fp4::Product p2 = make_gu(true);
        p2.dst = dHflat2.as<float>();
        fp4::run(p2, nullptr);
        fp4::Product p16 = make_gu(false);
        p16.dst = nullptr;
        p16.dst_f16 = dHflat16.as<uint16_t>();
        fp4::run(p16, nullptr);
        sync_ck("moe flat gate/up");
    }
    const auto Hflat = down<float>(dHflat, (size_t) rows * (size_t) L.FF);
    const auto Hflat2 = down<float>(dHflat2, (size_t) rows * (size_t) L.FF);
    const auto Hflat16 = down<uint16_t>(dHflat16, (size_t) rows * (size_t) L.FF);
    bool flat_ok = std::memcmp(Hflat16.data(), h_ref16.data(), h_ref16.size() * 2) == 0 &&
                   std::memcmp(Hflat.data(), Hflat2.data(), Hflat.size() * 4) == 0;
    if (!flat_ok) fail("moe flat gate/up differs from group H (FP16) or from the blobs[] pointer path");
    bool flat16_ok = true;
    for (size_t i = 0; i < Hflat.size(); ++i)
        if (Hflat16[i] != f32_to_f16_bits(Hflat[i])) {
            flat16_ok = false;
            break;
        }
    if (!flat16_ok) fail("moe flat gate/up dst_f16 differs from the FP32 rows rounded");
    std::printf("  moe flat gate/up (base/stride, blobs[], blk_off early exit, f16): %s\n",
                (flat_ok && flat16_ok) ? "ok" : "FAIL");
    ok = ok && flat_ok && flat16_ok;

    // quantize_f16 of the FP16 H planes is a bitwise copy plus ones
    Dev da4h_flat((size_t) rows * (size_t) L.FF * 2), dgsh_flat((size_t) rows * 4);
    fp4::quantize_f16(dHflat16.as<uint16_t>(), dbounds.as<int32_t>(), dtoff_blocks.as<int32_t>(), L.E, da4h_flat.p,
                      dgsh_flat.as<float>(), L.FF, L.FF, rows, nullptr);
    sync_ck("moe flat quantize_f16");
    const auto h16copy = down<uint16_t>(da4h_flat, (size_t) rows * (size_t) L.FF);
    const auto gsh_flat = down<float>(dgsh_flat, (size_t) rows);
    bool qf_ok = std::memcmp(h16copy.data(), Hflat16.data(), Hflat16.size() * 2) == 0;
    for (float v : gsh_flat) qf_ok = qf_ok && f32_bits(v) == f32_bits(1.0f);
    if (!qf_ok) fail("moe flat quantize_f16 copy/ones");
    std::printf("  moe flat quantize_f16 (bitwise copy, ones): %s\n", qf_ok ? "ok" : "FAIL");
    ok = ok && qf_ok;

    // flat down: float nonscatter, float scatter (dst_ids), half scatter
    std::vector<int32_t> perm((size_t) rows);
    for (int64_t r = 0; r < rows; ++r) perm[(size_t) r] = (int32_t) r;
    std::mt19937_64 prng(0x5CA77E12ull);
    std::shuffle(perm.begin(), perm.end(), prng);
    Dev ddid(perm.size() * 4); up(ddid, perm);
    Dev dDn((size_t) rows * (size_t) L.N * 4), dDscat((size_t) rows * (size_t) L.N * 4);
    Dev dDscat16((size_t) (rows + guard_rows) * (size_t) L.N * 2);
    auto make_dn = [&]() {
        fp4::Product p;
        p.n = L.E;
        p.base = dblobs.as<uint8_t>();
        p.stride = L.stride;
        p.w_off = L.down_off; p.w_rows = L.N; p.w_cols = L.FF;
        p.a4 = da4h_flat.p; p.gs = dgsh_flat.as<float>();
        p.bounds = dbounds.as<int32_t>(); p.blk_off = dblk_off.as<int32_t>(); p.blocks = blocks;
        p.ids = nullptr; p.swiglu = false; p.ld_dst = L.N; p.max_rows = 7;
        return p;
    };
    {
        fp4::Product p = make_dn();
        p.dst = dDn.as<float>();
        fp4::run(p, nullptr);
        fp4::Product ps = make_dn();
        ps.dst = dDscat.as<float>();
        ps.dst_ids = ddid.as<int32_t>();
        fp4::run(ps, nullptr);
        ck(cudaMemset(dDscat16.p, 0xA5, dDscat16.bytes), "memset scatter16");
        fp4::Product ph = make_dn();
        ph.dst = nullptr;
        ph.dst_f16 = dDscat16.as<uint16_t>();
        ph.dst_ids = ddid.as<int32_t>();
        fp4::run(ph, nullptr);
        sync_ck("moe flat down scatter");
    }
    const auto Dn = down<float>(dDn, (size_t) rows * (size_t) L.N);
    const auto Dscat = down<float>(dDscat, (size_t) rows * (size_t) L.N);
    const auto Dscat16 = down<uint16_t>(dDscat16, (size_t) (rows + guard_rows) * (size_t) L.N);
    bool scatter_ok = true, scatter16_ok = true;
    for (int64_t r = 0; r < rows && scatter_ok && scatter16_ok; ++r) {
        const int64_t drow = perm[(size_t) r];
        for (int64_t n = 0; n < L.N; ++n) {
            const size_t src = (size_t) r * L.N + (size_t) n;
            const size_t dst = (size_t) drow * L.N + (size_t) n;
            if (f32_bits(Dscat[dst]) != f32_bits(Dn[src])) scatter_ok = false;
            if (Dscat16[dst] != f32_to_f16_bits(Dn[src])) scatter16_ok = false;
        }
    }
    bool guard16 = true;
    for (size_t i = (size_t) rows * L.N; i < Dscat16.size(); ++i)
        if (Dscat16[i] != 0xA5A5u) guard16 = false;
    if (!scatter_ok) fail("moe flat down float scatter differs from the nonscatter rows");
    if (!scatter16_ok) fail("moe flat down half scatter differs from the FP32 rows rounded");
    if (!guard16) fail("moe flat down scatter wrote past the destination rows");
    std::printf("  moe flat down scatter (dst_ids float/half, guard): %s\n",
                (scatter_ok && scatter16_ok && guard16) ? "ok" : "FAIL");
    ok = ok && scatter_ok && scatter16_ok && guard16;

    // gather_tails: 16-byte tail as float4 per expert
    Dev dtails((size_t) L.E * 16);
    fp4::Product pt;
    pt.n = L.E;
    for (int e = 0; e < L.E; ++e) pt.blob[e] = dblobs.as<uint8_t>() + (size_t) e * L.stride;
    fp4::gather_tails(pt, L.tail_off, dtails.as<float>(), nullptr);
    sync_ck("moe gather_tails");
    const auto tails_h = down<float>(dtails, (size_t) L.E * 4);
    bool tails_ok = true;
    for (int e = 0; e < L.E; ++e)
        for (int j = 0; j < 4; ++j)
            tails_ok &= f32_bits(tails_h[(size_t) e * 4 + (size_t) j]) == f32_bits(L.tails[(size_t) e][(size_t) j]);
    if (!tails_ok) fail("moe gather_tails differs from the blob tails");
    std::printf("  moe gather_tails: %s\n", tails_ok ? "ok" : "FAIL");
    ok = ok && tails_ok;

    if (!ok) fail("moe group/flat checks failed");
    dump_vec(Hflat);
    dump_vec(Hflat16);
    dump_vec(dm_ref);
    dump_vec(Dn);
    dump_vec(Dscat16);
    dump_vec(tails_h);
}

// ---------------------------------------------------------------------------------------------------------------
// Benchmarks: CUDA events around preloaded products only; full quantize + product separately
// ---------------------------------------------------------------------------------------------------------------

struct Stat {
    double med_us = 0.0, p95_us = 0.0;
};
template <class F> Stat measure_us(F&& fn, int warm = 10, int samples = 30) {
    for (int i = 0; i < warm; ++i) fn();
    ck(cudaDeviceSynchronize(), "bench warmup");
    cudaEvent_t a, b;
    ck(cudaEventCreate(&a), "event");
    ck(cudaEventCreate(&b), "event");
    std::vector<double> t((size_t) samples);
    for (int i = 0; i < samples; ++i) {
        ck(cudaEventRecord(a), "record");
        fn();
        ck(cudaEventRecord(b), "record");
        ck(cudaEventSynchronize(b), "event sync");
        float ms = 0.0f;
        ck(cudaEventElapsedTime(&ms, a, b), "elapsed");
        t[(size_t) i] = (double) ms * 1000.0;
    }
    ck(cudaEventDestroy(a), "event destroy");
    ck(cudaEventDestroy(b), "event destroy");
    ck(cudaGetLastError(), "bench kernel");
    std::vector<double> s = t;
    std::sort(s.begin(), s.end());
    Stat st;
    st.med_us = s.size() % 2 == 0 ? 0.5 * (s[s.size() / 2 - 1] + s[s.size() / 2]) : s[s.size() / 2];
    const size_t p95i = (size_t) std::max(0.0, std::ceil(0.95 * (double) s.size()) - 1.0);
    st.p95_us = s[std::min(p95i, s.size() - 1)];
    return st;
}

void bench_finite(const std::vector<float>& v, const char* what) {
    size_t bad = 0;
    for (float f : v)
        if (!std::isfinite(f)) ++bad;
    if (bad) {
        std::fprintf(stderr, "ampere_moe_fp4_test: bench %s: %zu nonfinite outputs\n", what, bad);
        std::exit(1);
    }
}

void moe_bench() {
    const int64_t N = 2560, FF = 512;
    const int64_t gate_row = (N / 64) * 36, down_row = (FF / 64) * 36;
    const size_t gate_bytes = (size_t) (2 * FF) * (size_t) gate_row;
    const size_t down_bytes = (size_t) N * (size_t) down_row;
    const size_t tail_off = gate_bytes + down_bytes;
    const size_t stride = (tail_off + 16 + 255) / 256 * 256;
    const int EMAX = 5;
    std::mt19937_64 rng(0xE0C4B3ACull);
    std::vector<uint8_t> blobs((size_t) EMAX * stride, 0);
    for (size_t i = 0; i < blobs.size(); ++i) blobs[i] = (uint8_t) (rng() & 0xffu);
    const float tl[4] = {0.37f, 0.71f, 0.53f, 0.0f};
    for (int e = 0; e < EMAX; ++e) std::memcpy(blobs.data() + (size_t) e * stride + tail_off, tl, 16);
    Dev dblobs(blobs.size()); up(dblobs, blobs);

    auto run_shape = [&](const char* label, const std::vector<int32_t>& counts) {
        const int Eact = (int) counts.size();
        std::vector<int32_t> bounds((size_t) Eact + 1, 0);
        for (int e = 0; e < Eact; ++e) bounds[(size_t) e + 1] = bounds[(size_t) e] + counts[(size_t) e];
        const int64_t rows = bounds[(size_t) Eact];
        int32_t rmax = 0;
        for (int32_t c : counts) rmax = std::max(rmax, c);
        Dev dbounds(bounds.size() * 4); up(dbounds, bounds);
        Dev dtoff(((size_t) Eact + 1) * 4);
        fp4::plan(dbounds.as<int32_t>(), Eact, dtoff.as<int32_t>(), nullptr);
        std::vector<int32_t> ids((size_t) rows);
        for (int64_t r = 0; r < rows; ++r) ids[(size_t) r] = (int32_t) r;
        Dev dids(ids.size() * 4); up(dids, ids);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> x((size_t) rows * (size_t) N);
        for (float& v : x) v = nd(rng);
        Dev dx(x.size() * 4); up(dx, x);
        Dev da4x((size_t) rows * (size_t) N * 2), dgsx((size_t) rows * 4);
        fp4::quantize_tokens(dx.as<float>(), rows, N, N, da4x.p, dgsx.as<float>(), nullptr);
        Dev da4b((size_t) rows * (size_t) N * 2), dgsb((size_t) rows * 4);
        std::vector<float> ones((size_t) rows, 1.0f);
        Dev dones((size_t) rows * 4); up(dones, ones);
        std::vector<uint16_t> h16((size_t) rows * (size_t) FF, 0);
        std::mt19937_64 hrng(0x1234 + rows);
        for (size_t i = 0; i < h16.size(); ++i) h16[i] = f32_to_f16_bits((float) nd(hrng) * 0.1f);
        Dev dh16(h16.size() * 2); up(dh16, h16);
        Dev dHgt((size_t) rows * (size_t) FF * 4), dDn((size_t) rows * (size_t) N * 4);
        sync_ck("bench moe preload");

        fp4::Product gu;
        gu.n = Eact;
        for (int e = 0; e < Eact; ++e) gu.blob[e] = dblobs.as<uint8_t>() + (size_t) e * stride;
        gu.w_off = 0; gu.w_rows = 2 * FF; gu.w_cols = N;
        gu.a4 = da4x.p; gu.gs = dgsx.as<float>();
        gu.bounds = dbounds.as<int32_t>(); gu.tile_off = dtoff.as<int32_t>();
        gu.ids = dids.as<int32_t>(); gu.tokens = rows; gu.swiglu = true; gu.tail_off = tail_off;
        gu.dst = dHgt.as<float>(); gu.ld_dst = FF; gu.max_rows = rmax;
        fp4::Product gu_full = gu;
        gu_full.a4 = da4b.p; gu_full.gs = dgsb.as<float>();

        const Stat s_prod = measure_us([&] { fp4::run(gu, nullptr); });
        // checksum the preloaded gate/up output before the full quantize+pair run overwrites it
        const auto Hout = down<float>(dHgt, (size_t) rows * (size_t) FF);
        bench_finite(Hout, "moe gate/up product");
        const uint64_t chk = fnv1a(Hout.data(), Hout.size() * 4);
        const Stat s_full = measure_us([&] {
            fp4::quantize_tokens(dx.as<float>(), rows, N, N, da4b.p, dgsb.as<float>(), nullptr);
            fp4::run(gu_full, nullptr);
        });
        const auto Hfull = down<float>(dHgt, (size_t) rows * (size_t) FF);
        bench_finite(Hfull, "moe gate/up full quantize+pair");
        const uint64_t chk_full = fnv1a(Hfull.data(), Hfull.size() * 4);

        fp4::Product dn;
        dn.n = Eact;
        for (int e = 0; e < Eact; ++e) dn.blob[e] = dblobs.as<uint8_t>() + (size_t) e * stride;
        dn.w_off = gate_bytes; dn.w_rows = N; dn.w_cols = FF;
        dn.a4 = dh16.p; dn.gs = dones.as<float>();
        dn.bounds = dbounds.as<int32_t>(); dn.tile_off = dtoff.as<int32_t>();
        dn.ids = nullptr; dn.tokens = rows; dn.swiglu = false;
        dn.dst = dDn.as<float>(); dn.ld_dst = N; dn.max_rows = rmax;
        const Stat s_down = measure_us([&] { fp4::run(dn, nullptr); });
        const auto Dout = down<float>(dDn, (size_t) rows * (size_t) N);
        bench_finite(Dout, "moe down");
        const uint64_t chkd = fnv1a(Dout.data(), Dout.size() * 4);
        std::printf("bench moe shape=%s rows=%lld max_rows=%d N=%lld FF=%lld "
                    "kernel=ada_gemm_kernel<true,true> product_med_us=%.2f product_p95_us=%.2f "
                    "full_quantize_pair_med_us=%.2f full_quantize_pair_p95_us=%.2f checksum=%016llx full_checksum=%016llx\n",
                    label, (long long) rows, (int) rmax, (long long) N, (long long) FF, s_prod.med_us, s_prod.p95_us,
                    s_full.med_us, s_full.p95_us, (unsigned long long) chk, (unsigned long long) chk_full);
        std::printf("bench moe shape=%s rows=%lld max_rows=%d N=%lld FF=%lld "
                    "kernel=ada_gemm_kernel<false,false> product_med_us=%.2f product_p95_us=%.2f checksum=%016llx\n",
                    label, (long long) rows, (int) rmax, (long long) N, (long long) FF, s_down.med_us, s_down.p95_us,
                    (unsigned long long) chkd);
    };

    for (int32_t r : {1, 63, 128, 129, 512}) {
        char label[64];
        std::snprintf(label, sizeof(label), "uniform2x%d", (int) r);
        run_shape(label, {r, r});
    }
    run_shape("skew5", {1, 63, 128, 129, 512});
}
void run_checks(const char* dump_path) {
    decode_checks();
    moe_packed_decode_checks();
    moe_exhaustive_decode();
    moe_k_checks();
    moe_group_and_flat_checks();
    if (dump_path) {
        FILE* f = std::fopen(dump_path, "wb");
        if (!f) {
            std::fprintf(stderr, "ampere_moe_fp4_test: cannot open %s\n", dump_path);
            std::exit(1);
        }
        size_t wrote = 0;
        if (!g_dump.empty()) wrote = std::fwrite(g_dump.data(), 1, g_dump.size(), f);
        if (wrote != g_dump.size()) {
            std::fprintf(stderr, "ampere_moe_fp4_test: dump %s: fwrite wrote %zu of %zu bytes\n", dump_path, wrote,
                         g_dump.size());
            std::fclose(f);
            std::exit(1);
        }
        if (std::fflush(f) != 0) {
            std::fprintf(stderr, "ampere_moe_fp4_test: dump %s: fflush failed\n", dump_path);
            std::fclose(f);
            std::exit(1);
        }
        if (std::fclose(f) != 0) {
            std::fprintf(stderr, "ampere_moe_fp4_test: dump %s: fclose failed\n", dump_path);
            std::exit(1);
        }
        struct stat st {};
        if (stat(dump_path, &st) != 0) {
            std::fprintf(stderr, "ampere_moe_fp4_test: dump %s: stat failed\n", dump_path);
            std::exit(1);
        }
        if (st.st_size < 0 || (uint64_t) st.st_size != (uint64_t) g_dump.size()) {
            std::fprintf(stderr, "ampere_moe_fp4_test: dump %s: on-disk size %lld != reported %zu bytes\n", dump_path,
                         (long long) st.st_size, g_dump.size());
            std::exit(1);
        }
        std::printf("dump: %zu bytes (on-disk stat %lld) fnv=%016llx -> %s\n", g_dump.size(), (long long) st.st_size,
                    (unsigned long long) fnv1a(g_dump.data(), g_dump.size()), dump_path);
    }
}

}  // namespace

int main(int argc, char** argv) {
#if BASALT_CUDA_CC != 80 && BASALT_CUDA_CC != 86
    std::printf("ampere_moe_fp4_test: needs sm_80 or sm_86 build (build is sm_%d), skipped\n", BASALT_CUDA_CC);
    return 77;
#endif
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("ampere_moe_fp4_test: no CUDA device, skipped\n");
        return 77;
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) return 77;
    if (prop.major * 10 + prop.minor != BASALT_CUDA_CC) {
        std::printf("ampere_moe_fp4_test: needs sm_%d (device is %d.%d), skipped\n", BASALT_CUDA_CC, prop.major, prop.minor);
        return 77;
    }
    bool check = false, bench = false;
    const char* dump_path = nullptr;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--check") == 0) check = true;
        else if (std::strcmp(argv[i], "--bench") == 0) bench = true;
        else if (std::strcmp(argv[i], "--dump") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "ampere_moe_fp4_test: --dump needs FILE\n");
                return 2;
            }
            dump_path = argv[++i];
        } else {
            std::fprintf(stderr, "usage: %s [--check] [--dump FILE] | --bench\n", argv[0]);
            return 2;
        }
    }
    if (!check && !bench) check = true;
    if (check) {
        std::printf("ampere_moe_fp4_test: check on sm_%d (D=%d)\n", BASALT_CUDA_CC, BASALT_CUDA_CC);
        run_checks(dump_path);
        if (g_fail) {
            std::printf("ampere_moe_fp4_test: %d failures\n", g_fail);
            return 1;
        }
        std::printf("ampere_moe_fp4_test: all ok\n");
    }
    if (bench) {
        moe_bench();
    }
    return 0;
}
