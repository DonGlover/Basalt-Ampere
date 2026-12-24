// src/prefill/fp4_scale_decode.cuh - the NVFP4 weight decode of the MoE FP4 kernel below sm_89 (src/prefill/moe_fp4.cu): the
// UE4M3 scale and the packed E2M1 codes into FP16 pairs.
#pragma once

#include <cstdint>

#include <cuda_fp16.h>

namespace basalt::prefill {

// Packed half2 multiply (no FTZ: signed zeros preserved): the MoE pre-MMA weight scaling step.
__device__ __forceinline__ uint32_t fp4_hmul2_f16x2(uint32_t a, uint32_t b) {
    const __half2 r = __hmul2(*reinterpret_cast<const __half2*>(&a), *reinterpret_cast<const __half2*>(&b));
    return *reinterpret_cast<const uint32_t*>(&r);
}

// The scale operand of fp4_moe_packed_b0_b1: the UE4M3 value times 128 as two identical FP16 lanes.  The code shifted
// into a half is value / 256, a normal or a subnormal; 448 * 128 is still a finite half, so the product is exact.
__device__ __forceinline__ uint32_t fp4_moe_scale(uint32_t sb) {
    uint32_t a = sb & 127u;
    a = a == 127u ? 0u : a << 7;   // the NaN code as 0
    return fp4_hmul2_f16x2(a | (a << 16), 0x78007800u);   // * 32768
}

// One packed MoE weight word (four E2M1 nibbles: n0 bits 0-3, n1 bits 4-7, n2 bits 8-11, n3 bits 12-15) decoded
// and scaled by the sub-block's scale (fp4_moe_scale) into the two pre-MMA operand registers
// b0 = half2(n0, n2) * scale and b1 = half2(n1, n3) * scale.  A code's exponent and mantissa at a half's lowest exponent
// bits are its value / 2^14, zero and the subnormal 0.5 included: * 128 is exact, and the scale's own 128 makes the rest,
// so the one rounding is the product's.  Shared by ada_gemm_kernel and its direct test probe.
__device__ __forceinline__ void fp4_moe_packed_b0_b1(uint16_t raw16, uint32_t scale128, uint32_t& b0, uint32_t& b1) {
    const uint32_t r = raw16 | ((uint32_t) raw16 << 8);   // n0, n1 in the low half, n2, n3 at the same bits of the high
    const uint32_t w0 = ((r << 9) & 0x0E000E00u) | ((r << 12) & 0x80008000u);
    const uint32_t w1 = ((r << 5) & 0x0E000E00u) | ((r << 8) & 0x80008000u);
    b0 = fp4_hmul2_f16x2(fp4_hmul2_f16x2(w0, 0x58005800u), scale128);
    b1 = fp4_hmul2_f16x2(fp4_hmul2_f16x2(w1, 0x58005800u), scale128);
}

}  // namespace basalt::prefill
