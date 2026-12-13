// Philox4x32-10: a counter-based random number generator (Salmon et al.,
// "Parallel random numbers: as easy as 1, 2, 3", SC 2011; the Random123
// library). It is a keyed bijection: 10 rounds scramble a 128-bit counter
// with a 64-bit key into 128 random-looking bits (4 x uint32).
//
// Why counter-based: there is no state to carry from one number to the next.
// Number n of season s is philox(counter built from n and s, key = seed), so
// any thread can compute any season's numbers directly, and results do not
// depend on how seasons are split between threads (or, in Phase 3, between
// GPU threads).
//
// Stream layout (same as cuRAND's curand_init(seed, subsequence = season, 0)):
//   key     = (seed low 32 bits, seed high 32 bits)
//   counter = (block low, block high, season low, season high), block = n / 4
//   number n = output word n % 4 of that block
//
// Everything here is CFB_HD (hd.hpp): the GPU runs the same code.
#pragma once

#include <cstddef>
#include <cstdint>

#include "hd.hpp"

namespace cfb {

// Four 32-bit words. A plain array in a struct rather than std::array, whose
// member functions are not available in GPU code.
struct PhiloxBlock {
    std::uint32_t w[4];
    CFB_HD std::uint32_t& operator[](std::size_t i) { return w[i]; }
    CFB_HD const std::uint32_t& operator[](std::size_t i) const { return w[i]; }
};

CFB_HD inline PhiloxBlock philox4x32_10(PhiloxBlock ctr, std::uint32_t k0, std::uint32_t k1) {
    constexpr std::uint32_t M0 = 0xD2511F53u, M1 = 0xCD9E8D57u;  // round multipliers
    constexpr std::uint32_t W0 = 0x9E3779B9u, W1 = 0xBB67AE85u;  // key schedule (golden ratio, sqrt 3)
    for (int round = 0; round < 10; ++round) {
        if (round > 0) {
            k0 += W0;
            k1 += W1;
        }
        // 32 x 32 -> 64-bit products, split into high and low words.
        const std::uint64_t p0 = std::uint64_t{M0} * ctr[0];
        const std::uint64_t p1 = std::uint64_t{M1} * ctr[2];
        const auto hi0 = static_cast<std::uint32_t>(p0 >> 32), lo0 = static_cast<std::uint32_t>(p0);
        const auto hi1 = static_cast<std::uint32_t>(p1 >> 32), lo1 = static_cast<std::uint32_t>(p1);
        ctr = PhiloxBlock{{hi1 ^ ctr[1] ^ k0, lo1, hi0 ^ ctr[3] ^ k1, lo0}};
    }
    return ctr;
}

// One season's stream of uint32 numbers. Remembers the last block, because
// a game reads its numbers mostly in order (4 numbers per Philox call).
class PhiloxStream {
public:
    CFB_HD PhiloxStream(std::uint64_t seed, std::uint64_t season)
        : k0_(static_cast<std::uint32_t>(seed)), k1_(static_cast<std::uint32_t>(seed >> 32)),
          s0_(static_cast<std::uint32_t>(season)), s1_(static_cast<std::uint32_t>(season >> 32)) {}

    CFB_HD std::uint32_t operator()(std::uint64_t n) {
        const std::uint64_t block = n >> 2;
        if (block != block_) {
            out_ = philox4x32_10(counter(block), k0_, k1_);
            block_ = block;
        }
        return out_[n & 3];
    }

    // Numbers first .. first+count-1 into out[0 .. count-1]: one Philox call
    // per block of 4, in order, without the per-number cache check.
    CFB_HD void fill(std::uint64_t first, std::uint32_t* out, int count) {
        std::uint64_t n = first;
        const std::uint64_t end = first + static_cast<std::uint64_t>(count);
        while (n < end) {
            const std::uint64_t block = n >> 2;
            const PhiloxBlock b = philox4x32_10(counter(block), k0_, k1_);
            for (std::uint64_t j = n & 3; j < 4 && n < end; ++j, ++n) *out++ = b[j];
        }
    }

private:
    CFB_HD PhiloxBlock counter(std::uint64_t block) const {
        return PhiloxBlock{{static_cast<std::uint32_t>(block), static_cast<std::uint32_t>(block >> 32), s0_, s1_}};
    }

    std::uint32_t k0_, k1_, s0_, s1_;
    std::uint64_t block_ = ~std::uint64_t{0};  // no block computed yet
    PhiloxBlock out_{};
};

}  // namespace cfb
