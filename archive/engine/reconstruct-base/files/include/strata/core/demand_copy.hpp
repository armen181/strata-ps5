// Opt-in host copy for large expert blobs. Each streaming copy is fenced before
// returning; the verifier still fences and publishes its completed plan.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define Q38_HAVE_STREAM_COPY 1
#endif
namespace strata::core::detail {
#if defined(Q38_HAVE_STREAM_COPY)
__attribute__((target("avx2"), noinline)) inline
void stream_copy_avx2(void* output, const void* input, size_t n) {
    auto* dst = static_cast<unsigned char*>(output);
    auto* src = static_cast<const unsigned char*>(input);
    while (n && (reinterpret_cast<uintptr_t>(dst) & 31)) { *dst++ = *src++; --n; }
    size_t j = 0;
    for (; j + 128 <= n; j += 128) {
        const auto a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src+j));
        const auto b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src+j+32));
        const auto c = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src+j+64));
        const auto d = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src+j+96));
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst+j),a);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst+j+32),b);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst+j+64),c);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst+j+96),d);
    }
    _mm_sfence();
    if (j < n) std::memcpy(dst+j,src+j,n-j);
}
#endif
inline void demand_copy(void* dst, const void* src, size_t n) {
#if defined(Q38_HAVE_STREAM_COPY)
    static const bool enabled = [] {
        const char* v = std::getenv("STRATA_PS5_STREAM_COPY");
        return v && std::strcmp(v,"1") == 0 && __builtin_cpu_supports("avx2");
    }();
    if (enabled && n >= 262144) { stream_copy_avx2(dst,src,n); return; }
#endif
    std::memcpy(dst,src,n);
}
} // namespace strata::core::detail
