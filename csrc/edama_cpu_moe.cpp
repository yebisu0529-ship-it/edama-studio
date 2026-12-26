#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__AVX512F__)
#include <immintrin.h>
#define EDAMA_HAS_AVX512 1
#else
#define EDAMA_HAS_AVX512 0
#endif

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define EDAMA_HAS_AVX2_FMA 1
#else
#define EDAMA_HAS_AVX2_FMA 0
#endif

#if defined(_WIN32)
#define EDAMA_API __declspec(dllexport)
#else
#define EDAMA_API __attribute__((visibility("default")))
#endif

namespace {

class PersistentPool {
public:
    explicit PersistentPool(int32_t workers) : num_workers_(std::max(1, workers)) {
        if (num_workers_ > 1) {
            threads_.reserve(static_cast<size_t>(num_workers_ - 1));
            for (int32_t wid = 1; wid < num_workers_; ++wid) {
                threads_.emplace_back([this, wid]() { worker_loop(wid); });
            }
        }
    }

    ~PersistentPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++epoch_;
        }
        cv_start_.notify_all();
        for (auto& t : threads_) {
            if (t.joinable()) t.join();
        }
    }

    int32_t num_workers() const { return num_workers_; }

    template <typename Fn>
    void parallel_for(int32_t active_threads, Fn&& fn) {
        int32_t use_t = std::clamp(active_threads, 1, num_workers_);
        if (use_t <= 1) {
            fn(0, 1);
            return;
        }
        std::function<void(int32_t, int32_t)> task = std::forward<Fn>(fn);
        {
            std::lock_guard<std::mutex> lk(mu_);
            job_ = &task;
            active_workers_ = use_t;
            remaining_ = use_t - 1;
            ++epoch_;
        }
        cv_start_.notify_all();
        task(0, use_t);
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [this]() { return remaining_ == 0; });
        job_ = nullptr;
    }

private:
    void worker_loop(int32_t wid) {
        uint64_t seen_epoch = 0;
        for (;;) {
            const std::function<void(int32_t, int32_t)>* cur_job = nullptr;
            int32_t cur_active = 1;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_start_.wait(lk, [this, seen_epoch]() { return epoch_ != seen_epoch; });
                seen_epoch = epoch_;
                if (stop_) return;
                cur_job = job_;
                cur_active = active_workers_;
            }
            if (cur_job != nullptr && wid < cur_active) {
                (*cur_job)(wid, cur_active);
                std::lock_guard<std::mutex> lk(mu_);
                --remaining_;
                if (remaining_ == 0) {
                    cv_done_.notify_one();
                }
            }
        }
    }

    int32_t num_workers_;
    int32_t active_workers_ = 1;
    int32_t remaining_ = 0;
    uint64_t epoch_ = 0;
    bool stop_ = false;
    const std::function<void(int32_t, int32_t)>* job_ = nullptr;
    std::mutex mu_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    std::vector<std::thread> threads_;
};

PersistentPool& global_pool() {
    static PersistentPool pool([]() {
        unsigned hc = std::thread::hardware_concurrency();
        if (hc == 0) hc = 1;
        return std::min<int32_t>(static_cast<int32_t>(hc), 32);
    }());
    return pool;
}

uint32_t g_fp16_to_fp32_bits[65536];
std::once_flag g_fp16_init_flag;

inline void init_fp16_table() {
    std::call_once(g_fp16_init_flag, []() {
        for (uint32_t h = 0; h < 65536; ++h) {
            uint32_t sign = (h & 0x8000u) << 16;
            uint32_t exp = (h >> 10) & 0x1Fu;
            uint32_t mant = h & 0x03FFu;
            uint32_t f = 0;
            if (exp == 0) {
                if (mant == 0) {
                    f = sign;
                } else {
                    exp = 1;
                    while ((mant & 0x0400u) == 0) {
                        mant <<= 1;
                        --exp;
                    }
                    mant &= 0x03FFu;
                    f = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
                }
            } else if (exp == 31) {
                f = sign | 0x7F800000u | (mant << 13);
            } else {
                f = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
            }
            g_fp16_to_fp32_bits[h] = f;
        }
    });
}

inline float fp16_to_f32(uint16_t h) {
    float out;
    std::memcpy(&out, &g_fp16_to_fp32_bits[h], sizeof(float));
    return out;
}

inline float bf16_to_f32(uint16_t b) {
    uint32_t bits = static_cast<uint32_t>(b) << 16;
    float out;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
}

inline float apply_act(float u, int32_t is_relu2) {
    if (is_relu2) {
        return (u > 0.0f) ? (u * u) : 0.0f;
    }
    return u / (1.0f + std::exp(-u));
}

inline void quantize_a8_row(const float* src, float* dst, int32_t n) {
    float amax = 0.0f;
    for (int32_t i = 0; i < n; ++i) {
        float av = std::fabs(src[i]);
        if (av > amax) amax = av;
    }
    float sx = amax / 127.0f;
    if (sx < 1e-12f) sx = 1e-12f;
    float inv_sx = 1.0f / sx;
    for (int32_t i = 0; i < n; ++i) {
        float q = std::rint(src[i] * inv_sx);
        if (q < -127.0f) q = -127.0f;
        if (q > 127.0f) q = 127.0f;
        dst[i] = q * sx;
    }
}

inline void deinterleave4(const float* v, int32_t d, float* v0, float* v1, float* v2, float* v3) {
    int32_t nb = d >> 2;
    for (int32_t i = 0; i < nb; ++i) {
        int32_t base = i << 2;
        v0[i] = v[base + 0];
        v1[i] = v[base + 1];
        v2[i] = v[base + 2];
        v3[i] = v[base + 3];
    }
}

inline void deinterleave2(const float* v, int32_t d, float* v0, float* v1) {
    int32_t nb = d >> 1;
    for (int32_t i = 0; i < nb; ++i) {
        int32_t base = i << 1;
        v0[i] = v[base + 0];
        v1[i] = v[base + 1];
    }
}

#if EDAMA_HAS_AVX512
inline void dot_q2_group64_4rows_avx512(
    const uint8_t* q_base,
    size_t row_bytes,
    const uint16_t* s_base,
    size_t sc_stride,
    int32_t n_groups,
    const float* v0,
    const float* v1,
    const float* v2,
    const float* v3,
    float& out0,
    float& out1,
    float& out2,
    float& out3
) {
    const __m128i mask3 = _mm_set1_epi8(0x03);
    const __m128i ones = _mm_set1_epi8(0x01);
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    __m512 acc2 = _mm512_setzero_ps();
    __m512 acc3 = _mm512_setzero_ps();

    const uint8_t* q0 = q_base;
    const uint8_t* q1 = q_base + row_bytes;
    const uint8_t* q2 = q_base + 2 * row_bytes;
    const uint8_t* q3 = q_base + 3 * row_bytes;

    const uint16_t* s0 = s_base;
    const uint16_t* s1 = s_base + sc_stride;
    const uint16_t* s2 = s_base + 2 * sc_stride;
    const uint16_t* s3 = s_base + 3 * sc_stride;

    for (int32_t g = 0; g < n_groups; ++g) {
        const int32_t qb = g << 4;
        const __m512 zv0 = _mm512_loadu_ps(v0 + qb);
        const __m512 zv1 = _mm512_loadu_ps(v1 + qb);
        const __m512 zv2 = _mm512_loadu_ps(v2 + qb);
        const __m512 zv3 = _mm512_loadu_ps(v3 + qb);

        auto accum_row = [&](const uint8_t* qr, const uint16_t* sr, __m512& acc) {
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qr + qb));
            const __m128i c0 = _mm_sub_epi8(_mm_and_si128(raw, mask3), ones);
            const __m128i c1 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 2), mask3), ones);
            const __m128i c2 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), mask3), ones);
            const __m128i c3 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 6), mask3), ones);
            __m512 gacc = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(c0)), zv0);
            gacc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(c1)), zv1, gacc);
            gacc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(c2)), zv2, gacc);
            gacc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(c3)), zv3, gacc);
            acc = _mm512_fmadd_ps(gacc, _mm512_set1_ps(fp16_to_f32(sr[g])), acc);
        };
        accum_row(q0, s0, acc0);
        accum_row(q1, s1, acc1);
        accum_row(q2, s2, acc2);
        accum_row(q3, s3, acc3);
    }
    out0 = _mm512_reduce_add_ps(acc0);
    out1 = _mm512_reduce_add_ps(acc1);
    out2 = _mm512_reduce_add_ps(acc2);
    out3 = _mm512_reduce_add_ps(acc3);
}

inline float dot_q2_group64_row_avx512(
    const uint8_t* q_row,
    const uint16_t* s_row,
    int32_t n_groups,
    const float* v0,
    const float* v1,
    const float* v2,
    const float* v3
) {
    const __m128i mask3 = _mm_set1_epi8(0x03);
    const __m128i ones = _mm_set1_epi8(0x01);
    __m512 acc = _mm512_setzero_ps();
    for (int32_t g = 0; g < n_groups; ++g) {
        const int32_t qb = g << 4;
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q_row + qb));
        const __m128i c0 = _mm_sub_epi8(_mm_and_si128(raw, mask3), ones);
        const __m128i c1 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 2), mask3), ones);
        const __m128i c2 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), mask3), ones);
        const __m128i c3 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 6), mask3), ones);
        __m512 gacc = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(c0)), _mm512_loadu_ps(v0 + qb));
        gacc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(c1)), _mm512_loadu_ps(v1 + qb), gacc);
        gacc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(c2)), _mm512_loadu_ps(v2 + qb), gacc);
        gacc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(c3)), _mm512_loadu_ps(v3 + qb), gacc);
        acc = _mm512_fmadd_ps(gacc, _mm512_set1_ps(fp16_to_f32(s_row[g])), acc);
    }
    return _mm512_reduce_add_ps(acc);
}

inline void dot_int4_group64_4rows_avx512(
    const uint8_t* p_base,
    size_t row_bytes,
    const uint16_t* s_base,
    size_t sc_stride,
    int32_t n_groups,
    const float* v0,
    const float* v1,
    float& out0,
    float& out1,
    float& out2,
    float& out3
) {
    const __m128i mask_f = _mm_set1_epi8(0x0F);
    const __m128i eight = _mm_set1_epi8(0x08);
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    __m512 acc2 = _mm512_setzero_ps();
    __m512 acc3 = _mm512_setzero_ps();

    const uint8_t* p0 = p_base;
    const uint8_t* p1 = p_base + row_bytes;
    const uint8_t* p2 = p_base + 2 * row_bytes;
    const uint8_t* p3 = p_base + 3 * row_bytes;

    const uint16_t* s0 = s_base;
    const uint16_t* s1 = s_base + sc_stride;
    const uint16_t* s2 = s_base + 2 * sc_stride;
    const uint16_t* s3 = s_base + 3 * sc_stride;

    for (int32_t g = 0; g < n_groups; ++g) {
        const int32_t qb = g << 5;
        const __m512 zv0_0 = _mm512_loadu_ps(v0 + qb);
        const __m512 zv0_1 = _mm512_loadu_ps(v0 + qb + 16);
        const __m512 zv1_0 = _mm512_loadu_ps(v1 + qb);
        const __m512 zv1_1 = _mm512_loadu_ps(v1 + qb + 16);

        auto accum_row = [&](const uint8_t* pr, const uint16_t* sr, __m512& acc) {
            const __m128i raw0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pr + qb));
            const __m128i raw1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pr + qb + 16));
            const __m128i lo0 = _mm_sub_epi8(_mm_and_si128(raw0, mask_f), eight);
            const __m128i hi0 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw0, 4), mask_f), eight);
            const __m128i lo1 = _mm_sub_epi8(_mm_and_si128(raw1, mask_f), eight);
            const __m128i hi1 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw1, 4), mask_f), eight);

            __m512 gacc = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo0)), zv0_0);
            gacc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi0)), zv1_0, gacc);
            gacc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo1)), zv0_1, gacc);
            gacc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi1)), zv1_1, gacc);
            acc = _mm512_fmadd_ps(gacc, _mm512_set1_ps(bf16_to_f32(sr[g])), acc);
        };
        accum_row(p0, s0, acc0);
        accum_row(p1, s1, acc1);
        accum_row(p2, s2, acc2);
        accum_row(p3, s3, acc3);
    }
    out0 = _mm512_reduce_add_ps(acc0);
    out1 = _mm512_reduce_add_ps(acc1);
    out2 = _mm512_reduce_add_ps(acc2);
    out3 = _mm512_reduce_add_ps(acc3);
}

inline float dot_int4_group64_row_avx512(
    const uint8_t* p_row,
    const uint16_t* s_row,
    int32_t n_groups,
    const float* v0,
    const float* v1
) {
    const __m128i mask_f = _mm_set1_epi8(0x0F);
    const __m128i eight = _mm_set1_epi8(0x08);
    __m512 acc = _mm512_setzero_ps();
    for (int32_t g = 0; g < n_groups; ++g) {
        const int32_t qb = g << 5;
        const __m128i raw0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p_row + qb));
        const __m128i raw1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p_row + qb + 16));
        const __m128i lo0 = _mm_sub_epi8(_mm_and_si128(raw0, mask_f), eight);
        const __m128i hi0 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw0, 4), mask_f), eight);
        const __m128i lo1 = _mm_sub_epi8(_mm_and_si128(raw1, mask_f), eight);
        const __m128i hi1 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw1, 4), mask_f), eight);

        __m512 gacc = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo0)), _mm512_loadu_ps(v0 + qb));
        gacc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi0)), _mm512_loadu_ps(v1 + qb), gacc);
        gacc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo1)), _mm512_loadu_ps(v0 + qb + 16), gacc);
        gacc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi1)), _mm512_loadu_ps(v1 + qb + 16), gacc);
        acc = _mm512_fmadd_ps(gacc, _mm512_set1_ps(bf16_to_f32(s_row[g])), acc);
    }
    return _mm512_reduce_add_ps(acc);
}
#endif

#if EDAMA_HAS_AVX2_FMA
inline float hsum256(__m256 x) {
    __m128 hi = _mm256_extractf128_ps(x, 1);
    __m128 lo = _mm256_castps256_ps128(x);
    __m128 s = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(s);
    __m128 s2 = _mm_add_ps(s, shuf);
    shuf = _mm_movehl_ps(shuf, s2);
    __m128 s3 = _mm_add_ss(s2, shuf);
    return _mm_cvtss_f32(s3);
}

inline float dot_q2_group64_row_avx2(
    const uint8_t* q_row,
    const uint16_t* s_row,
    int32_t n_groups,
    const float* v0,
    const float* v1,
    const float* v2,
    const float* v3
) {
    const __m128i mask3 = _mm_set1_epi8(0x03);
    const __m128i ones = _mm_set1_epi8(0x01);
    __m256 acc = _mm256_setzero_ps();

    for (int32_t g = 0; g < n_groups; ++g) {
        int32_t qb = g << 4;
        __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q_row + qb));
        __m128i c0 = _mm_sub_epi8(_mm_and_si128(raw, mask3), ones);
        __m128i c1 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 2), mask3), ones);
        __m128i c2 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), mask3), ones);
        __m128i c3 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 6), mask3), ones);

        __m256 gacc = _mm256_setzero_ps();

        gacc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(c0)), _mm256_loadu_ps(v0 + qb), gacc);
        gacc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(c0, 8))), _mm256_loadu_ps(v0 + qb + 8), gacc);

        gacc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(c1)), _mm256_loadu_ps(v1 + qb), gacc);
        gacc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(c1, 8))), _mm256_loadu_ps(v1 + qb + 8), gacc);

        gacc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(c2)), _mm256_loadu_ps(v2 + qb), gacc);
        gacc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(c2, 8))), _mm256_loadu_ps(v2 + qb + 8), gacc);

        gacc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(c3)), _mm256_loadu_ps(v3 + qb), gacc);
        gacc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(c3, 8))), _mm256_loadu_ps(v3 + qb + 8), gacc);

        float scale = fp16_to_f32(s_row[g]);
        acc = _mm256_fmadd_ps(gacc, _mm256_set1_ps(scale), acc);
    }
    return hsum256(acc);
}

inline float dot_int4_group64_row_avx2(
    const uint8_t* p_row,
    const uint16_t* s_row,
    int32_t n_groups,
    const float* v0,
    const float* v1
) {
    const __m128i mask_f = _mm_set1_epi8(0x0F);
    const __m128i eight = _mm_set1_epi8(0x08);
    __m256 acc = _mm256_setzero_ps();

    for (int32_t g = 0; g < n_groups; ++g) {
        int32_t qb = g << 5;
        __m256 gacc = _mm256_setzero_ps();

        for (int32_t h = 0; h < 2; ++h) {
            int32_t off = qb + (h << 4);
            __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p_row + off));
            __m128i lo = _mm_sub_epi8(_mm_and_si128(raw, mask_f), eight);
            __m128i hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), mask_f), eight);

            gacc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), _mm256_loadu_ps(v0 + off), gacc);
            gacc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), _mm256_loadu_ps(v0 + off + 8), gacc);
            gacc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), _mm256_loadu_ps(v1 + off), gacc);
            gacc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), _mm256_loadu_ps(v1 + off + 8), gacc);
        }

        float scale = bf16_to_f32(s_row[g]);
        acc = _mm256_fmadd_ps(gacc, _mm256_set1_ps(scale), acc);
    }
    return hsum256(acc);
}
#endif

inline float dot_q2_group64_row_scalar(
    const uint8_t* q_row,
    const uint16_t* s_row,
    int32_t n_groups,
    const float* v0,
    const float* v1,
    const float* v2,
    const float* v3
) {
    float acc = 0.0f;
    for (int32_t g = 0; g < n_groups; ++g) {
        int32_t qb = g << 4;
        float gacc = 0.0f;
        for (int32_t b = 0; b < 16; ++b) {
            uint8_t byte = q_row[qb + b];
            float c0 = static_cast<float>(static_cast<int32_t>(byte & 0x03u) - 1);
            float c1 = static_cast<float>(static_cast<int32_t>((byte >> 2) & 0x03u) - 1);
            float c2 = static_cast<float>(static_cast<int32_t>((byte >> 4) & 0x03u) - 1);
            float c3 = static_cast<float>(static_cast<int32_t>((byte >> 6) & 0x03u) - 1);
            gacc += c0 * v0[qb + b] + c1 * v1[qb + b] + c2 * v2[qb + b] + c3 * v3[qb + b];
        }
        acc += gacc * fp16_to_f32(s_row[g]);
    }
    return acc;
}

inline float dot_int4_group64_row_scalar(
    const uint8_t* p_row,
    const uint16_t* s_row,
    int32_t n_groups,
    const float* v0,
    const float* v1
) {
    float acc = 0.0f;
    for (int32_t g = 0; g < n_groups; ++g) {
        int32_t qb = g << 5;
        float gacc = 0.0f;
        for (int32_t b = 0; b < 32; ++b) {
            uint8_t byte = p_row[qb + b];
            float lo = static_cast<float>(static_cast<int32_t>(byte & 0x0Fu) - 8);
            float hi = static_cast<float>(static_cast<int32_t>((byte >> 4) & 0x0Fu) - 8);
            gacc += lo * v0[qb + b] + hi * v1[qb + b];
        }
        acc += gacc * bf16_to_f32(s_row[g]);
    }
    return acc;
}

struct ActivePair {
    int32_t tok;
    int32_t exp;
    float w;
};

int32_t effective_threads(int32_t req) {
    if (req > 0) return req;
    int32_t max_t = global_pool().num_workers();
    return std::clamp(max_t / 2, 1, 8);
}

}  // namespace

extern "C" {

EDAMA_API int32_t edama_cpu_moe_backend_info(void) {
    int32_t flags = 1;
#if EDAMA_HAS_AVX2_FMA
    flags |= 2;
#endif
#if EDAMA_HAS_AVX512
    flags |= 8;
#endif
    return flags;
}

EDAMA_API void edama_cpu_moe_ternary_f32(
    const float* x,
    const int32_t* top_k_idx,
    const float* top_k_w,
    const uint8_t* up_q2,
    const uint16_t* up_scales_fp16,
    const uint8_t* down_q2,
    const uint16_t* down_scales_fp16,
    float* out,
    int32_t T,
    int32_t K,
    int32_t M,
    int32_t E,
    int32_t top_k,
    int32_t is_relu2,
    int32_t num_threads
) {
    init_fp16_table();
    std::memset(out, 0, static_cast<size_t>(T) * static_cast<size_t>(K) * sizeof(float));
    if (T <= 0 || K <= 0 || M <= 0 || E <= 0 || top_k <= 0) return;

    std::vector<ActivePair> pairs;
    pairs.reserve(static_cast<size_t>(T) * static_cast<size_t>(top_k));
    for (int32_t t = 0; t < T; ++t) {
        for (int32_t slot = 0; slot < top_k; ++slot) {
            int32_t e = top_k_idx[t * top_k + slot];
            if (e >= 0 && e < E) {
                pairs.push_back(ActivePair{t, e, top_k_w[t * top_k + slot]});
            }
        }
    }
    if (pairs.empty()) return;
    std::sort(pairs.begin(), pairs.end(), [](const ActivePair& a, const ActivePair& b) {
        return a.exp < b.exp;
    });

    const int32_t S = static_cast<int32_t>(pairs.size());
    const int32_t g_k = K >> 6;
    const int32_t g_m = M >> 6;
    const int32_t nb_k = K >> 2;
    const int32_t nb_m = M >> 2;
    const int32_t n_thr = effective_threads(num_threads);

    std::vector<float> xv0(static_cast<size_t>(T) * nb_k);
    std::vector<float> xv1(static_cast<size_t>(T) * nb_k);
    std::vector<float> xv2(static_cast<size_t>(T) * nb_k);
    std::vector<float> xv3(static_cast<size_t>(T) * nb_k);
    for (int32_t t = 0; t < T; ++t) {
        deinterleave4(
            x + static_cast<size_t>(t) * K,
            K,
            xv0.data() + static_cast<size_t>(t) * nb_k,
            xv1.data() + static_cast<size_t>(t) * nb_k,
            xv2.data() + static_cast<size_t>(t) * nb_k,
            xv3.data() + static_cast<size_t>(t) * nb_k
        );
    }

    std::vector<float> hidden(static_cast<size_t>(S) * M);
#if EDAMA_HAS_AVX512
    if ((M & 3) == 0) {
        const int32_t m_blocks = M >> 2;
        const int64_t up_blocks = static_cast<int64_t>(S) * m_blocks;
        global_pool().parallel_for(n_thr, [&](int32_t wid, int32_t total_w) {
            int64_t chunk = (up_blocks + total_w - 1) / total_w;
            int64_t start = static_cast<int64_t>(wid) * chunk;
            int64_t end = std::min(start + chunk, up_blocks);
            for (int64_t blk = start; blk < end; ++blk) {
                int32_t s = static_cast<int32_t>(blk / m_blocks);
                int32_t row = static_cast<int32_t>(blk % m_blocks) << 2;
                const ActivePair ap = pairs[s];
                const size_t row_off = (static_cast<size_t>(ap.exp) * M + row) * nb_k;
                const size_t sc_off = (static_cast<size_t>(ap.exp) * M + row) * g_k;
                const float* v0 = xv0.data() + static_cast<size_t>(ap.tok) * nb_k;
                const float* v1 = xv1.data() + static_cast<size_t>(ap.tok) * nb_k;
                const float* v2 = xv2.data() + static_cast<size_t>(ap.tok) * nb_k;
                const float* v3 = xv3.data() + static_cast<size_t>(ap.tok) * nb_k;
                float u0, u1, u2, u3;
                dot_q2_group64_4rows_avx512(up_q2 + row_off, static_cast<size_t>(nb_k), up_scales_fp16 + sc_off, static_cast<size_t>(g_k), g_k, v0, v1, v2, v3, u0, u1, u2, u3);
                float* hdst = hidden.data() + static_cast<size_t>(s) * M + row;
                hdst[0] = apply_act(u0, is_relu2);
                hdst[1] = apply_act(u1, is_relu2);
                hdst[2] = apply_act(u2, is_relu2);
                hdst[3] = apply_act(u3, is_relu2);
            }
        });
    } else
#endif
    {
        const int64_t up_total = static_cast<int64_t>(S) * static_cast<int64_t>(M);
        global_pool().parallel_for(n_thr, [&](int32_t wid, int32_t total_w) {
            int64_t chunk = (up_total + total_w - 1) / total_w;
            int64_t start = static_cast<int64_t>(wid) * chunk;
            int64_t end = std::min(start + chunk, up_total);
            for (int64_t idx = start; idx < end; ++idx) {
                int32_t s = static_cast<int32_t>(idx / M);
                int32_t row = static_cast<int32_t>(idx % M);
                const ActivePair ap = pairs[s];
                const size_t row_off = (static_cast<size_t>(ap.exp) * M + row) * nb_k;
                const size_t sc_off = (static_cast<size_t>(ap.exp) * M + row) * g_k;
                const float* v0 = xv0.data() + static_cast<size_t>(ap.tok) * nb_k;
                const float* v1 = xv1.data() + static_cast<size_t>(ap.tok) * nb_k;
                const float* v2 = xv2.data() + static_cast<size_t>(ap.tok) * nb_k;
                const float* v3 = xv3.data() + static_cast<size_t>(ap.tok) * nb_k;
#if EDAMA_HAS_AVX512
                float u = dot_q2_group64_row_avx512(up_q2 + row_off, up_scales_fp16 + sc_off, g_k, v0, v1, v2, v3);
#elif EDAMA_HAS_AVX2_FMA
                float u = dot_q2_group64_row_avx2(up_q2 + row_off, up_scales_fp16 + sc_off, g_k, v0, v1, v2, v3);
#else
                float u = dot_q2_group64_row_scalar(up_q2 + row_off, up_scales_fp16 + sc_off, g_k, v0, v1, v2, v3);
#endif
                hidden[idx] = apply_act(u, is_relu2);
            }
        });
    }

    std::vector<float> hv0(static_cast<size_t>(S) * nb_m);
    std::vector<float> hv1(static_cast<size_t>(S) * nb_m);
    std::vector<float> hv2(static_cast<size_t>(S) * nb_m);
    std::vector<float> hv3(static_cast<size_t>(S) * nb_m);
    for (int32_t s = 0; s < S; ++s) {
        deinterleave4(
            hidden.data() + static_cast<size_t>(s) * M,
            M,
            hv0.data() + static_cast<size_t>(s) * nb_m,
            hv1.data() + static_cast<size_t>(s) * nb_m,
            hv2.data() + static_cast<size_t>(s) * nb_m,
            hv3.data() + static_cast<size_t>(s) * nb_m
        );
    }

    std::vector<float> y_buf(static_cast<size_t>(S) * K);
#if EDAMA_HAS_AVX512
    if ((K & 3) == 0) {
        const int32_t k_blocks = K >> 2;
        const int64_t dn_blocks = static_cast<int64_t>(S) * k_blocks;
        global_pool().parallel_for(n_thr, [&](int32_t wid, int32_t total_w) {
            int64_t chunk = (dn_blocks + total_w - 1) / total_w;
            int64_t start = static_cast<int64_t>(wid) * chunk;
            int64_t end = std::min(start + chunk, dn_blocks);
            for (int64_t blk = start; blk < end; ++blk) {
                int32_t s = static_cast<int32_t>(blk / k_blocks);
                int32_t row = static_cast<int32_t>(blk % k_blocks) << 2;
                const ActivePair ap = pairs[s];
                const size_t row_off = (static_cast<size_t>(ap.exp) * K + row) * nb_m;
                const size_t sc_off = (static_cast<size_t>(ap.exp) * K + row) * g_m;
                const float* v0 = hv0.data() + static_cast<size_t>(s) * nb_m;
                const float* v1 = hv1.data() + static_cast<size_t>(s) * nb_m;
                const float* v2 = hv2.data() + static_cast<size_t>(s) * nb_m;
                const float* v3 = hv3.data() + static_cast<size_t>(s) * nb_m;
                float* ydst = y_buf.data() + static_cast<size_t>(s) * K + row;
                dot_q2_group64_4rows_avx512(down_q2 + row_off, static_cast<size_t>(nb_m), down_scales_fp16 + sc_off, static_cast<size_t>(g_m), g_m, v0, v1, v2, v3, ydst[0], ydst[1], ydst[2], ydst[3]);
            }
        });
    } else
#endif
    {
        const int64_t down_total = static_cast<int64_t>(S) * static_cast<int64_t>(K);
        global_pool().parallel_for(n_thr, [&](int32_t wid, int32_t total_w) {
            int64_t chunk = (down_total + total_w - 1) / total_w;
            int64_t start = static_cast<int64_t>(wid) * chunk;
            int64_t end = std::min(start + chunk, down_total);
            for (int64_t idx = start; idx < end; ++idx) {
                int32_t s = static_cast<int32_t>(idx / K);
                int32_t row = static_cast<int32_t>(idx % K);
                const ActivePair ap = pairs[s];
                const size_t row_off = (static_cast<size_t>(ap.exp) * K + row) * nb_m;
                const size_t sc_off = (static_cast<size_t>(ap.exp) * K + row) * g_m;
                const float* v0 = hv0.data() + static_cast<size_t>(s) * nb_m;
                const float* v1 = hv1.data() + static_cast<size_t>(s) * nb_m;
                const float* v2 = hv2.data() + static_cast<size_t>(s) * nb_m;
                const float* v3 = hv3.data() + static_cast<size_t>(s) * nb_m;
#if EDAMA_HAS_AVX512
                y_buf[idx] = dot_q2_group64_row_avx512(down_q2 + row_off, down_scales_fp16 + sc_off, g_m, v0, v1, v2, v3);
#elif EDAMA_HAS_AVX2_FMA
                y_buf[idx] = dot_q2_group64_row_avx2(down_q2 + row_off, down_scales_fp16 + sc_off, g_m, v0, v1, v2, v3);
#else
                y_buf[idx] = dot_q2_group64_row_scalar(down_q2 + row_off, down_scales_fp16 + sc_off, g_m, v0, v1, v2, v3);
#endif
            }
        });
    }

    for (int32_t s = 0; s < S; ++s) {
        const ActivePair ap = pairs[s];
        const float* src = y_buf.data() + static_cast<size_t>(s) * K;
        float* dst = out + static_cast<size_t>(ap.tok) * K;
        const float w = ap.w;
        for (int32_t k = 0; k < K; ++k) {
            dst[k] += src[k] * w;
        }
    }
}

EDAMA_API void edama_cpu_moe_int4_f32(
    const float* x,
    const int32_t* top_k_idx,
    const float* top_k_w,
    const uint8_t* up_packed,
    const uint16_t* up_scales_bf16,
    const uint8_t* down_packed,
    const uint16_t* down_scales_bf16,
    float* out,
    int32_t T,
    int32_t K,
    int32_t M,
    int32_t E,
    int32_t top_k,
    int32_t is_relu2,
    int32_t is_w4a8,
    int32_t num_threads
) {
    std::memset(out, 0, static_cast<size_t>(T) * static_cast<size_t>(K) * sizeof(float));
    if (T <= 0 || K <= 0 || M <= 0 || E <= 0 || top_k <= 0) return;

    std::vector<ActivePair> pairs;
    pairs.reserve(static_cast<size_t>(T) * static_cast<size_t>(top_k));
    for (int32_t t = 0; t < T; ++t) {
        for (int32_t slot = 0; slot < top_k; ++slot) {
            int32_t e = top_k_idx[t * top_k + slot];
            if (e >= 0 && e < E) {
                pairs.push_back(ActivePair{t, e, top_k_w[t * top_k + slot]});
            }
        }
    }
    if (pairs.empty()) return;
    std::sort(pairs.begin(), pairs.end(), [](const ActivePair& a, const ActivePair& b) {
        return a.exp < b.exp;
    });

    const int32_t S = static_cast<int32_t>(pairs.size());
    const int32_t g_k = K >> 6;
    const int32_t g_m = M >> 6;
    const int32_t nb_k = K >> 1;
    const int32_t nb_m = M >> 1;
    const int32_t n_thr = effective_threads(num_threads);

    std::vector<float> tmp_row;
    if (is_w4a8) {
        tmp_row.resize(static_cast<size_t>(std::max(K, M)));
    }

    std::vector<float> xv0(static_cast<size_t>(T) * nb_k);
    std::vector<float> xv1(static_cast<size_t>(T) * nb_k);
    for (int32_t t = 0; t < T; ++t) {
        const float* row_in = x + static_cast<size_t>(t) * K;
        if (is_w4a8) {
            quantize_a8_row(row_in, tmp_row.data(), K);
            row_in = tmp_row.data();
        }
        deinterleave2(
            row_in,
            K,
            xv0.data() + static_cast<size_t>(t) * nb_k,
            xv1.data() + static_cast<size_t>(t) * nb_k
        );
    }

    std::vector<float> hidden(static_cast<size_t>(S) * M);
#if EDAMA_HAS_AVX512
    if ((M & 3) == 0) {
        const int32_t m_blocks = M >> 2;
        const int64_t up_blocks = static_cast<int64_t>(S) * m_blocks;
        global_pool().parallel_for(n_thr, [&](int32_t wid, int32_t total_w) {
            int64_t chunk = (up_blocks + total_w - 1) / total_w;
            int64_t start = static_cast<int64_t>(wid) * chunk;
            int64_t end = std::min(start + chunk, up_blocks);
            for (int64_t blk = start; blk < end; ++blk) {
                int32_t s = static_cast<int32_t>(blk / m_blocks);
                int32_t row = static_cast<int32_t>(blk % m_blocks) << 2;
                const ActivePair ap = pairs[s];
                const size_t row_off = (static_cast<size_t>(ap.exp) * M + row) * nb_k;
                const size_t sc_off = (static_cast<size_t>(ap.exp) * M + row) * g_k;
                const float* v0 = xv0.data() + static_cast<size_t>(ap.tok) * nb_k;
                const float* v1 = xv1.data() + static_cast<size_t>(ap.tok) * nb_k;
                float u0, u1, u2, u3;
                dot_int4_group64_4rows_avx512(up_packed + row_off, static_cast<size_t>(nb_k), up_scales_bf16 + sc_off, static_cast<size_t>(g_k), g_k, v0, v1, u0, u1, u2, u3);
                float* hdst = hidden.data() + static_cast<size_t>(s) * M + row;
                hdst[0] = apply_act(u0, is_relu2);
                hdst[1] = apply_act(u1, is_relu2);
                hdst[2] = apply_act(u2, is_relu2);
                hdst[3] = apply_act(u3, is_relu2);
            }
        });
    } else
#endif
    {
        const int64_t up_total = static_cast<int64_t>(S) * static_cast<int64_t>(M);
        global_pool().parallel_for(n_thr, [&](int32_t wid, int32_t total_w) {
            int64_t chunk = (up_total + total_w - 1) / total_w;
            int64_t start = static_cast<int64_t>(wid) * chunk;
            int64_t end = std::min(start + chunk, up_total);
            for (int64_t idx = start; idx < end; ++idx) {
                int32_t s = static_cast<int32_t>(idx / M);
                int32_t row = static_cast<int32_t>(idx % M);
                const ActivePair ap = pairs[s];
                const size_t row_off = (static_cast<size_t>(ap.exp) * M + row) * nb_k;
                const size_t sc_off = (static_cast<size_t>(ap.exp) * M + row) * g_k;
                const float* v0 = xv0.data() + static_cast<size_t>(ap.tok) * nb_k;
                const float* v1 = xv1.data() + static_cast<size_t>(ap.tok) * nb_k;
#if EDAMA_HAS_AVX512
                float u = dot_int4_group64_row_avx512(up_packed + row_off, up_scales_bf16 + sc_off, g_k, v0, v1);
#elif EDAMA_HAS_AVX2_FMA
                float u = dot_int4_group64_row_avx2(up_packed + row_off, up_scales_bf16 + sc_off, g_k, v0, v1);
#else
                float u = dot_int4_group64_row_scalar(up_packed + row_off, up_scales_bf16 + sc_off, g_k, v0, v1);
#endif
                hidden[idx] = apply_act(u, is_relu2);
            }
        });
    }

    std::vector<float> hv0(static_cast<size_t>(S) * nb_m);
    std::vector<float> hv1(static_cast<size_t>(S) * nb_m);
    for (int32_t s = 0; s < S; ++s) {
        const float* row_in = hidden.data() + static_cast<size_t>(s) * M;
        if (is_w4a8) {
            quantize_a8_row(row_in, tmp_row.data(), M);
            row_in = tmp_row.data();
        }
        deinterleave2(
            row_in,
            M,
            hv0.data() + static_cast<size_t>(s) * nb_m,
            hv1.data() + static_cast<size_t>(s) * nb_m
        );
    }

    std::vector<float> y_buf(static_cast<size_t>(S) * K);
#if EDAMA_HAS_AVX512
    if ((K & 3) == 0) {
        const int32_t k_blocks = K >> 2;
        const int64_t dn_blocks = static_cast<int64_t>(S) * k_blocks;
        global_pool().parallel_for(n_thr, [&](int32_t wid, int32_t total_w) {
            int64_t chunk = (dn_blocks + total_w - 1) / total_w;
            int64_t start = static_cast<int64_t>(wid) * chunk;
            int64_t end = std::min(start + chunk, dn_blocks);
            for (int64_t blk = start; blk < end; ++blk) {
                int32_t s = static_cast<int32_t>(blk / k_blocks);
                int32_t row = static_cast<int32_t>(blk % k_blocks) << 2;
                const ActivePair ap = pairs[s];
                const size_t row_off = (static_cast<size_t>(ap.exp) * K + row) * nb_m;
                const size_t sc_off = (static_cast<size_t>(ap.exp) * K + row) * g_m;
                const float* v0 = hv0.data() + static_cast<size_t>(s) * nb_m;
                const float* v1 = hv1.data() + static_cast<size_t>(s) * nb_m;
                float* ydst = y_buf.data() + static_cast<size_t>(s) * K + row;
                dot_int4_group64_4rows_avx512(down_packed + row_off, static_cast<size_t>(nb_m), down_scales_bf16 + sc_off, static_cast<size_t>(g_m), g_m, v0, v1, ydst[0], ydst[1], ydst[2], ydst[3]);
            }
        });
    } else
#endif
    {
        const int64_t down_total = static_cast<int64_t>(S) * static_cast<int64_t>(K);
        global_pool().parallel_for(n_thr, [&](int32_t wid, int32_t total_w) {
            int64_t chunk = (down_total + total_w - 1) / total_w;
            int64_t start = static_cast<int64_t>(wid) * chunk;
            int64_t end = std::min(start + chunk, down_total);
            for (int64_t idx = start; idx < end; ++idx) {
                int32_t s = static_cast<int32_t>(idx / K);
                int32_t row = static_cast<int32_t>(idx % K);
                const ActivePair ap = pairs[s];
                const size_t row_off = (static_cast<size_t>(ap.exp) * K + row) * nb_m;
                const size_t sc_off = (static_cast<size_t>(ap.exp) * K + row) * g_m;
                const float* v0 = hv0.data() + static_cast<size_t>(s) * nb_m;
                const float* v1 = hv1.data() + static_cast<size_t>(s) * nb_m;
#if EDAMA_HAS_AVX512
                y_buf[idx] = dot_int4_group64_row_avx512(down_packed + row_off, down_scales_bf16 + sc_off, g_m, v0, v1);
#elif EDAMA_HAS_AVX2_FMA
                y_buf[idx] = dot_int4_group64_row_avx2(down_packed + row_off, down_scales_bf16 + sc_off, g_m, v0, v1);
#else
                y_buf[idx] = dot_int4_group64_row_scalar(down_packed + row_off, down_scales_bf16 + sc_off, g_m, v0, v1);
#endif
            }
        });
    }

    for (int32_t s = 0; s < S; ++s) {
        const ActivePair ap = pairs[s];
        const float* src = y_buf.data() + static_cast<size_t>(s) * K;
        float* dst = out + static_cast<size_t>(ap.tok) * K;
        const float w = ap.w;
        for (int32_t k = 0; k < K; ++k) {
            dst[k] += src[k] * w;
        }
    }
}

}  // extern "C"
