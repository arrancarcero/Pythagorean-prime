// Blackwell sm_120 256-Bit Consecutive-Sum Pythagorean Hybrid Prime Hunter
// Stage 1: Consecutive-Sum Pythagorean Wheel Pre-Sieve (30-wheel x 7 x 11 x 13 + primes <= 250,000)
//          in 32 KB on-chip SRAM — eliminates ~95.5% of all 256-bit integers using pure 32-bit inner loops!
// Stage 2: Exact 4-limb 256-bit Montgomery CIOS Strong Miller-Rabin (12 bases: 2..37) on survivors.
// Supports any unsigned 255-bit range up to 5.78 x 10^76 (incl. 10^75 Quattuorvigintillion) in < 1 MB VRAM!

#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <vector>

#define TILE_BYTES 32768u
#define TILE_WORDS (TILE_BYTES / 4u)
#define TILE_SPAN  (30ULL * TILE_BYTES)  // 983,040 integers per block
#define THREADS_PER_BLOCK 256

struct u256 {
    uint64_t w[4];  // little-endian: w[0] = bits 0..63, w[3] = bits 192..255
};

__constant__ uint8_t C_RES[8] = {1, 7, 11, 13, 17, 19, 23, 29};
__constant__ uint8_t C_BIT[30] = {
    255, 0, 255, 255, 255, 255, 255, 1, 255, 255,
    255, 2, 255, 3,   255, 255, 255, 4, 255, 5,
    255, 255, 255, 6, 255, 255, 255, 255, 255, 7
};
__constant__ uint8_t C_WHEEL_1001[1001];

// ── Exact 256-Bit Arithmetic Helpers ──────────────────────────────────────────

__device__ __forceinline__ u256 u256_add_u64(u256 a, uint64_t b) {
    u256 r = a;
    uint64_t s = r.w[0] + b;
    uint64_t c = (s < r.w[0]) ? 1ULL : 0ULL;
    r.w[0] = s;
    #pragma unroll
    for (int i = 1; i < 4; ++i) {
        s = r.w[i] + c;
        c = (s < r.w[i]) ? 1ULL : 0ULL;
        r.w[i] = s;
    }
    return r;
}

__device__ __forceinline__ u256 u256_add(u256 a, u256 b) {
    u256 r;
    uint64_t c = 0ULL;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint64_t s1 = a.w[i] + b.w[i];
        uint64_t c1 = (s1 < a.w[i]) ? 1ULL : 0ULL;
        uint64_t s2 = s1 + c;
        uint64_t c2 = (s2 < s1) ? 1ULL : 0ULL;
        r.w[i] = s2;
        c = c1 + c2;
    }
    return r;
}

__device__ __forceinline__ u256 u256_sub(u256 a, u256 b) {
    u256 r;
    uint64_t borrow = 0ULL;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint64_t d1 = a.w[i] - b.w[i];
        uint64_t b1 = (a.w[i] < b.w[i]) ? 1ULL : 0ULL;
        uint64_t d2 = d1 - borrow;
        uint64_t b2 = (d1 < borrow) ? 1ULL : 0ULL;
        r.w[i] = d2;
        borrow = b1 + b2;
    }
    return r;
}

__device__ __forceinline__ bool u256_ge(u256 a, u256 b) {
    if (a.w[3] != b.w[3]) return a.w[3] > b.w[3];
    if (a.w[2] != b.w[2]) return a.w[2] > b.w[2];
    if (a.w[1] != b.w[1]) return a.w[1] > b.w[1];
    return a.w[0] >= b.w[0];
}

__device__ __forceinline__ bool u256_eq(u256 a, u256 b) {
    return (a.w[0] == b.w[0]) && (a.w[1] == b.w[1]) && (a.w[2] == b.w[2]) && (a.w[3] == b.w[3]);
}

__device__ __forceinline__ u256 u256_add_mod(u256 a, u256 b, u256 mod) {
    u256 s = u256_add(a, b);
    if (u256_ge(s, mod)) s = u256_sub(s, mod);
    return s;
}

__device__ __forceinline__ uint32_t u256_mod_u32(u256 a, uint32_t p) {
    // Exact Horner reduction mod p for p <= 2^20 (zero overflow)
    uint64_t p64 = (uint64_t)p;
    uint64_t two64_mod = (0ULL - p64) % p64;
    uint64_t r = a.w[3] % p64;
    r = (r * two64_mod + (a.w[2] % p64)) % p64;
    r = (r * two64_mod + (a.w[1] % p64)) % p64;
    r = (r * two64_mod + (a.w[0] % p64)) % p64;
    return (uint32_t)r;
}

__device__ __forceinline__ uint64_t mac64(
    uint64_t a, uint64_t b, uint64_t acc, uint64_t carry_in, uint64_t* carry_out
) {
    uint64_t lo = a * b;
    uint64_t hi = __umul64hi(a, b);
    uint64_t s1 = lo + acc;
    uint64_t c1 = (s1 < lo) ? 1ULL : 0ULL;
    uint64_t s2 = s1 + carry_in;
    uint64_t c2 = (s2 < s1) ? 1ULL : 0ULL;
    *carry_out = hi + c1 + c2;
    return s2;
}

// ── Exact 4-Limb 256-Bit Montgomery CIOS Multiplication (valid for all odd N < 2^255) ──

__device__ __forceinline__ u256 mont_mul_256(u256 a, u256 b, u256 n, uint64_t n_prime) {
    uint64_t t[5] = {0ULL, 0ULL, 0ULL, 0ULL, 0ULL};

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint64_t c = 0ULL;
        const uint64_t ai = a.w[i];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            t[j] = mac64(ai, b.w[j], t[j], c, &c);
        }
        t[4] += c;

        const uint64_t m = t[0] * n_prime;
        uint64_t cr = 0ULL;
        (void)mac64(m, n.w[0], t[0], 0ULL, &cr);  // low 64 bits guaranteed 0
        #pragma unroll
        for (int j = 1; j < 4; ++j) {
            t[j - 1] = mac64(m, n.w[j], t[j], cr, &cr);
        }
        t[3] = t[4] + cr;
        t[4] = 0ULL;
    }

    u256 res = {{t[0], t[1], t[2], t[3]}};
    if (u256_ge(res, n)) res = u256_sub(res, n);
    return res;
}

__device__ __forceinline__ u256 mont_pow_256(
    u256 base_mont, u256 exp, u256 mod, uint64_t n_prime, u256 mont_one
) {
    // Find highest nonzero limb so smaller altitudes (e.g. 10^12..10^38) skip unused upper limbs!
    int top_limb = 3;
    while (top_limb > 0 && exp.w[top_limb] == 0ULL) top_limb--;

    u256 res = mont_one;
    u256 b = base_mont;
    for (int limb = 0; limb < top_limb; ++limb) {
        uint64_t e = exp.w[limb];
        for (int bit = 0; bit < 64; ++bit) {
            if (e & 1ULL) res = mont_mul_256(res, b, mod, n_prime);
            b = mont_mul_256(b, b, mod, n_prime);
            e >>= 1;
        }
    }
    uint64_t etop = exp.w[top_limb];
    while (etop > 0ULL) {
        if (etop & 1ULL) res = mont_mul_256(res, b, mod, n_prime);
        etop >>= 1;
        if (etop > 0ULL) b = mont_mul_256(b, b, mod, n_prime);
    }
    return res;
}

__device__ bool is_strong_probable_prime_256(u256 n) {
    // Valid for all odd n in [41 .. 2^255 - 1]
    uint64_t inv = 1ULL;
    #pragma unroll
    for (int i = 0; i < 6; ++i) {
        inv *= 2ULL - n.w[0] * inv;
    }
    const uint64_t n_prime = 0ULL - inv;

    // mont_one = 2^256 mod n, r2 = 2^512 mod n via exact modular doublings
    u256 cur = {{1ULL, 0ULL, 0ULL, 0ULL}};
    for (int i = 0; i < 256; ++i) cur = u256_add_mod(cur, cur, n);
    const u256 mont_one = cur;
    for (int i = 0; i < 256; ++i) cur = u256_add_mod(cur, cur, n);
    const u256 r2 = cur;

    const u256 one = {{1ULL, 0ULL, 0ULL, 0ULL}};
    const u256 n_minus_1 = u256_sub(n, one);
    const u256 mont_neg_one = u256_sub(n, mont_one);

    // Factor n - 1 = d * 2^s
    u256 d = n_minus_1;
    int s = 0;
    while (d.w[0] == 0ULL && (d.w[1] | d.w[2] | d.w[3]) != 0ULL) {
        d.w[0] = d.w[1];
        d.w[1] = d.w[2];
        d.w[2] = d.w[3];
        d.w[3] = 0ULL;
        s += 64;
    }
    if (d.w[0] != 0ULL) {
        int tz = __ffsll((long long)d.w[0]) - 1;
        if (tz > 0) {
            s += tz;
            d.w[0] = (d.w[0] >> tz) | (d.w[1] << (64 - tz));
            d.w[1] = (d.w[1] >> tz) | (d.w[2] << (64 - tz));
            d.w[2] = (d.w[2] >> tz) | (d.w[3] << (64 - tz));
            d.w[3] = d.w[3] >> tz;
        }
    }

    // 12 prime bases {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37}
    const uint64_t bases[12] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
    for (int bi = 0; bi < 12; ++bi) {
        u256 a = {{bases[bi], 0ULL, 0ULL, 0ULL}};
        if (u256_ge(a, n)) continue;
        u256 a_mont = mont_mul_256(a, r2, n, n_prime);
        u256 x = mont_pow_256(a_mont, d, n, n_prime, mont_one);
        if (u256_eq(x, mont_one) || u256_eq(x, mont_neg_one)) continue;
        bool pass = false;
        for (int r = 1; r < s; ++r) {
            x = mont_mul_256(x, x, n, n_prime);
            if (u256_eq(x, mont_neg_one)) {
                pass = true;
                break;
            }
            if (u256_eq(x, mont_one)) return false;
        }
        if (!pass) return false;
    }
    return true;
}

// ── Hybrid Stage 1 (Pythagorean 30x7x11x13 + Small Primes Pre-Sieve) + Stage 2 (256-bit MR) ──

__global__ void hybrid_256_kernel(
    const uint32_t* __restrict__ presieve_primes,
    uint32_t num_presieve,
    u256 base_tile0_lo,
    u256 req_lo,
    u256 req_hi,
    uint64_t* __restrict__ d_stats,      // [5]: total_primes, 4k+1, 4k+3, twins, presieve_survivors
    u256* __restrict__ d_samples,
    uint32_t* __restrict__ d_sample_cnt,
    uint32_t max_samples
) {
    __shared__ uint32_t smem[TILE_WORDS];
    uint8_t* smem_b = reinterpret_cast<uint8_t*>(smem);

    const uint64_t blk_offset = (uint64_t)blockIdx.x * TILE_SPAN;
    const u256 tile_lo = u256_add_u64(base_tile0_lo, blk_offset);

    const uint32_t base_mod = u256_mod_u32(tile_lo, 30030u) / 30u;
    for (uint32_t j = threadIdx.x; j < TILE_BYTES; j += THREADS_PER_BLOCK) {
        smem_b[j] = C_WHEEL_1001[(base_mod + j) % 1001u];
    }
    __syncthreads();

    // Stage 1: Pure 32-bit inner-loop pre-sieve using primes 17 .. P_MAX
    for (uint32_t pi = threadIdx.x; pi < num_presieve; pi += THREADS_PER_BLOCK) {
        const uint32_t p = presieve_primes[pi];
        const uint32_t rem = u256_mod_u32(tile_lo, p);
        uint32_t off = (rem == 0u) ? 0u : (p - rem);
        while (off < TILE_SPAN) {
            uint32_t byte_off = off / 30u;
            uint32_t r30 = off - byte_off * 30u;
            uint8_t bit = C_BIT[r30];
            if (bit != 255u) {
                uint32_t word_idx = byte_off >> 2;
                uint32_t shift = ((byte_off & 3u) << 3) | (uint32_t)bit;
                atomicOr(&smem[word_idx], 1u << shift);
            }
            off += p;
        }
    }
    __syncthreads();

    // Stage 2: 256-bit Montgomery Miller-Rabin ONLY on the ~4.5% pre-sieve survivors
    uint64_t loc_surv = 0;
    for (uint32_t j = threadIdx.x; j < TILE_BYTES; j += THREADS_PER_BLOCK) {
        const u256 base_x = u256_add_u64(tile_lo, (uint64_t)j * 30ULL);
        const u256 base_x29 = u256_add_u64(base_x, 29ULL);
        if (!u256_ge(base_x29, req_lo) || !u256_ge(req_hi, base_x)) {
            smem_b[j] = 0xFFu;
            continue;
        }
        uint32_t alive = (~(uint32_t)smem_b[j]) & 0xFFu;
        if (alive == 0u) continue;

        uint32_t verified_prime_bits = 0u;
        for (uint32_t b = 0; b < 8; ++b) {
            if (alive & (1u << b)) {
                u256 cand = u256_add_u64(base_x, (uint64_t)C_RES[b]);
                if (u256_ge(cand, req_lo) && u256_ge(req_hi, cand)) {
                    loc_surv++;
                    if (is_strong_probable_prime_256(cand)) {
                        verified_prime_bits |= (1u << b);
                    }
                }
            }
        }
        smem_b[j] = (uint8_t)((~verified_prime_bits) & 0xFFu);
    }
    __syncthreads();

    // Stage 3: Count verified primes, 4k+1 (Pythagorean) vs 4k+3, and twin prime pairs
    uint64_t loc_tot = 0, loc_4k1 = 0, loc_4k3 = 0, loc_tw = 0;
    for (uint32_t j = threadIdx.x; j < TILE_BYTES; j += THREADS_PER_BLOCK) {
        uint32_t alive = (~(uint32_t)smem_b[j]) & 0xFFu;
        if (alive == 0u) continue;
        const u256 base_x = u256_add_u64(tile_lo, (uint64_t)j * 30ULL);
        uint32_t odd_k = (uint32_t)((base_x.w[0] >> 1) & 1ULL);
        uint32_t m_4k1 = odd_k ? 0x66u : 0x99u;
        uint32_t m_4k3 = odd_k ? 0x99u : 0x66u;

        loc_tot += (uint64_t)__popc(alive);
        loc_4k1 += (uint64_t)__popc(alive & m_4k1);
        loc_4k3 += (uint64_t)__popc(alive & m_4k3);

        if ((alive & 0x0Cu) == 0x0Cu) loc_tw++;
        if ((alive & 0x30u) == 0x30u) loc_tw++;
        if ((alive & 0x80u) != 0u && (j + 1u) < TILE_BYTES) {
            if ((smem_b[j + 1u] & 0x01u) == 0u) loc_tw++;
        }
    }

    // Sequentially collect exact first max_samples verified 256-bit primes in ascending order
    if (max_samples > 0 && blockIdx.x == 0 && threadIdx.x == 0) {
        uint32_t cnt = 0;
        for (uint32_t j = 0; j < TILE_BYTES && cnt < max_samples; ++j) {
            uint32_t alive = (~(uint32_t)smem_b[j]) & 0xFFu;
            if (alive == 0u) continue;
            const u256 base_x = u256_add_u64(tile_lo, (uint64_t)j * 30ULL);
            for (uint32_t b = 0; b < 8 && cnt < max_samples; ++b) {
                if (alive & (1u << b)) {
                    d_samples[cnt++] = u256_add_u64(base_x, (uint64_t)C_RES[b]);
                }
            }
        }
        *d_sample_cnt = cnt;
    }

    __shared__ uint64_t red[5][THREADS_PER_BLOCK];
    red[0][threadIdx.x] = loc_tot;
    red[1][threadIdx.x] = loc_4k1;
    red[2][threadIdx.x] = loc_4k3;
    red[3][threadIdx.x] = loc_tw;
    red[4][threadIdx.x] = loc_surv;
    __syncthreads();

    for (uint32_t s = THREADS_PER_BLOCK / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            #pragma unroll
            for (int r = 0; r < 5; ++r) red[r][threadIdx.x] += red[r][threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        #pragma unroll
        for (int r = 0; r < 5; ++r) {
            atomicAdd((unsigned long long*)&d_stats[r], (unsigned long long)red[r][0]);
        }
    }
}

static bool g_inited = false;
static uint32_t* g_d_presieve = nullptr;
static uint32_t  g_num_presieve = 0;
static uint32_t  g_max_p_loaded = 0;

static void ensure_init(uint32_t max_p) {
    if (!g_inited) {
        uint8_t h_wheel[1001];
        const uint8_t res[8] = {1, 7, 11, 13, 17, 19, 23, 29};
        for (uint32_t k = 0; k < 1001; ++k) {
            uint8_t mask = 0;
            for (uint32_t b = 0; b < 8; ++b) {
                uint32_t v = 30u * k + res[b];
                if ((v % 7u == 0u) || (v % 11u == 0u) || (v % 13u == 0u)) mask |= (uint8_t)(1u << b);
            }
            h_wheel[k] = mask;
        }
        cudaMemcpyToSymbol(C_WHEEL_1001, h_wheel, sizeof(h_wheel));
        g_inited = true;
    }
    if (g_d_presieve && g_max_p_loaded == max_p) return;
    if (g_d_presieve) {
        cudaFree(g_d_presieve);
        g_d_presieve = nullptr;
    }
    std::vector<uint8_t> comp(max_p + 1, 0);
    std::vector<uint32_t> ps;
    for (uint32_t p = 2; p * p <= max_p; ++p) {
        if (!comp[p]) {
            for (uint32_t m = p * p; m <= max_p; m += p) comp[m] = 1;
        }
    }
    for (uint32_t p = 17; p <= max_p; ++p) {
        if (!comp[p]) ps.push_back(p);
    }
    cudaMalloc(&g_d_presieve, ps.size() * sizeof(uint32_t));
    cudaMemcpy(g_d_presieve, ps.data(), ps.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);
    g_num_presieve = (uint32_t)ps.size();
    g_max_p_loaded = max_p;
}

static inline u256 host_add_u64(u256 a, uint64_t b) {
    u256 r = a;
    uint64_t s = r.w[0] + b;
    uint64_t c = (s < r.w[0]) ? 1ULL : 0ULL;
    r.w[0] = s;
    for (int i = 1; i < 4; ++i) {
        s = r.w[i] + c;
        c = (s < r.w[i]) ? 1ULL : 0ULL;
        r.w[i] = s;
    }
    return r;
}

extern "C" __declspec(dllexport) int hybrid_sieve_256_gpu(
    const uint64_t* h_tile0_w4,    // 4 limbs
    const uint64_t* h_req_lo_w4,   // 4 limbs
    const uint64_t* h_req_hi_w4,   // 4 limbs
    uint32_t num_blocks,
    uint32_t presieve_max_p,
    uint64_t* h_stats_out,         // [5]: primes, 4k+1, 4k+3, twins, survivors
    uint64_t* h_samples_w4_out,    // size 4 * max_samples (contiguous u256 limbs)
    uint32_t* h_sample_cnt_out,
    uint32_t max_samples
) {
    ensure_init(presieve_max_p > 1000u ? presieve_max_p : 250000u);
    u256 base_tile0 = {{h_tile0_w4[0], h_tile0_w4[1], h_tile0_w4[2], h_tile0_w4[3]}};
    u256 req_lo     = {{h_req_lo_w4[0], h_req_lo_w4[1], h_req_lo_w4[2], h_req_lo_w4[3]}};
    u256 req_hi     = {{h_req_hi_w4[0], h_req_hi_w4[1], h_req_hi_w4[2], h_req_hi_w4[3]}};

    uint64_t* d_stats = nullptr;
    u256* d_samples = nullptr;
    uint32_t* d_scnt = nullptr;
    cudaMalloc(&d_stats, 5 * sizeof(uint64_t));
    cudaMemset(d_stats, 0, 5 * sizeof(uint64_t));
    if (max_samples > 0 && h_samples_w4_out) {
        cudaMalloc(&d_samples, (size_t)max_samples * sizeof(u256));
        cudaMalloc(&d_scnt, sizeof(uint32_t));
        cudaMemset(d_scnt, 0, sizeof(uint32_t));
    }

    // Batch blocks cleanly so each kernel stays far below Windows WDDM 2s TDR timeout
    const uint32_t BATCH_BLOCKS = 4u;
    for (uint32_t b0 = 0; b0 < num_blocks; b0 += BATCH_BLOCKS) {
        uint32_t nb = (num_blocks - b0 < BATCH_BLOCKS) ? (num_blocks - b0) : BATCH_BLOCKS;
        u256 batch_tile0 = host_add_u64(base_tile0, (uint64_t)b0 * TILE_SPAN);
        hybrid_256_kernel<<<nb, THREADS_PER_BLOCK>>>(
            g_d_presieve,
            g_num_presieve,
            batch_tile0,
            req_lo,
            req_hi,
            d_stats,
            (b0 == 0 && d_samples) ? d_samples : nullptr,
            (b0 == 0 && d_scnt) ? d_scnt : nullptr,
            (b0 == 0) ? max_samples : 0u
        );
        cudaError_t err = cudaDeviceSynchronize();
        if (err != cudaSuccess) {
            cudaFree(d_stats);
            if (d_samples) cudaFree(d_samples);
            if (d_scnt) cudaFree(d_scnt);
            return (int)err;
        }
    }

    cudaMemcpy(h_stats_out, d_stats, 5 * sizeof(uint64_t), cudaMemcpyDeviceToHost);
    if (d_samples && h_samples_w4_out && h_sample_cnt_out) {
        uint32_t sc = 0;
        cudaMemcpy(&sc, d_scnt, sizeof(uint32_t), cudaMemcpyDeviceToHost);
        if (sc > max_samples) sc = max_samples;
        *h_sample_cnt_out = sc;
        if (sc > 0) {
            cudaMemcpy(h_samples_w4_out, d_samples, (size_t)sc * sizeof(u256), cudaMemcpyDeviceToHost);
        }
    }

    cudaFree(d_stats);
    if (d_samples) cudaFree(d_samples);
    if (d_scnt) cudaFree(d_scnt);
    return 0;
}

extern "C" __declspec(dllexport) void free_hybrid_256() {
    if (g_d_presieve) {
        cudaFree(g_d_presieve);
        g_d_presieve = nullptr;
        g_num_presieve = 0;
        g_max_p_loaded = 0;
    }
}
