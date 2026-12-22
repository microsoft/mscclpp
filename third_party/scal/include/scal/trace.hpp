// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef SCAL_TRACE_HPP_
#define SCAL_TRACE_HPP_

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>

// Compile-time gate for per-warp GPU tracing (-DSCAL_TRACE=1).
// Default 0: all trace calls compile to no-ops (0 instructions, 0 register/SMEM/GMEM overhead).
#ifndef SCAL_TRACE
#define SCAL_TRACE 0
#endif

#if defined(__CUDACC__) || defined(__HIPCC__)
#define SCAL_TRACE_HD __host__ __device__ __forceinline__
#define SCAL_TRACE_D __device__ __forceinline__
#else
#define SCAL_TRACE_HD inline
#define SCAL_TRACE_D inline
#endif

namespace scal::trace {

// 16-byte wire format:
//   - Span begin: code = (phase << 1),        timestamp = clock_ns(), payload = user payload
//   - Span end:   code = (phase << 1) | 1u,   timestamp = clock_ns(), payload = user payload
//   - Total:      code = kTotalFlag | phase,  timestamp = total_ns,   payload = count
//   - Count:      code = kCountFlag | phase,  timestamp = value,      payload = attempts
// Span IDs are 28-bit (0..kSpanPhaseMask) so (phase << 1) never collides with kCountFlag;
// out-of-range span IDs are dropped. Total/count IDs remain 29-bit (0..kPhaseMask).
inline constexpr uint32_t kTotalFlag = 0x80000000u;
inline constexpr uint32_t kCountFlag = 0x20000000u;
inline constexpr uint32_t kFlagMask = 0xe0000000u;
inline constexpr uint32_t kPhaseMask = 0x1fffffffu;
inline constexpr uint32_t kSpanPhaseMask = kPhaseMask >> 1;  // 0x0fffffffu (28-bit span IDs)

struct alignas(16) Event {
  uint64_t timestamp;
  uint32_t code;
  int32_t payload;
};
static_assert(sizeof(Event) == 16, "scal::trace::Event must be 16 bytes");

struct BufferView {
  Event* events = nullptr;
  uint32_t* counts = nullptr;
  uint32_t cta_offset = 0u;
  uint32_t ctas = 0u;
  uint32_t warps_per_cta = 0u;
  uint32_t capacity = 0u;
  bool enabled = false;
};

#if SCAL_TRACE
SCAL_TRACE_HD uint64_t clock_ns() {
#if defined(__CUDA_ARCH__)
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
#elif defined(__HIP_DEVICE_COMPILE__)
  return static_cast<uint64_t>(__builtin_amdgcn_s_memrealtime());
#else
  return 0ull;
#endif
}
#else
SCAL_TRACE_HD constexpr uint64_t clock_ns() { return 0ull; }
#endif

namespace detail {

SCAL_TRACE_D void record(const BufferView& buf, uint64_t ts, uint32_t code, int32_t payload) {
#if SCAL_TRACE && (defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__))
  if (!buf.enabled || buf.events == nullptr || buf.counts == nullptr) return;
  const uint32_t cta = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
  if (cta < buf.cta_offset) return;
  const uint32_t rel_cta = cta - buf.cta_offset;
  const uint32_t tid = threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
  const uint32_t ws = static_cast<uint32_t>(warpSize);
  const uint32_t warp = tid / ws;
  const uint32_t lane = tid % ws;
  if (rel_cta < buf.ctas && warp < buf.warps_per_cta && lane == 0u) {
    const uint32_t track = rel_cta * buf.warps_per_cta + warp;
    const uint32_t idx = buf.counts[track]++;
    if (idx < buf.capacity) {
      buf.events[static_cast<size_t>(track) * buf.capacity + idx] = Event{ts, code, payload};
    }
  }
#else
  (void)buf;
  (void)ts;
  (void)code;
  (void)payload;
#endif
}

}  // namespace detail

SCAL_TRACE_D void begin(const BufferView& buf, uint32_t phase, int32_t payload = 0) {
#if SCAL_TRACE
  if (phase > kSpanPhaseMask) return;
  detail::record(buf, clock_ns(), (phase & kSpanPhaseMask) << 1, payload);
#else
  (void)buf;
  (void)phase;
  (void)payload;
#endif
}

SCAL_TRACE_D void end(const BufferView& buf, uint32_t phase, int32_t payload = 0) {
#if SCAL_TRACE
  if (phase > kSpanPhaseMask) return;
  detail::record(buf, clock_ns(), ((phase & kSpanPhaseMask) << 1) | 1u, payload);
#else
  (void)buf;
  (void)phase;
  (void)payload;
#endif
}

SCAL_TRACE_D void total(const BufferView& buf, uint32_t phase, uint64_t ns, int32_t count) {
#if SCAL_TRACE
  detail::record(buf, ns, kTotalFlag | (phase & kPhaseMask), count);
#else
  (void)buf;
  (void)phase;
  (void)ns;
  (void)count;
#endif
}

SCAL_TRACE_D void count(const BufferView& buf, uint32_t phase, uint64_t value, int32_t attempts) {
#if SCAL_TRACE
  detail::record(buf, value, kCountFlag | (phase & kPhaseMask), attempts);
#else
  (void)buf;
  (void)phase;
  (void)value;
  (void)attempts;
#endif
}

struct ScopedSpan {
#if SCAL_TRACE
  BufferView view_;
  uint32_t phase_;
  int32_t payload_;

  SCAL_TRACE_D ScopedSpan(const BufferView& view, uint32_t phase, int32_t payload = 0)
      : view_(view), phase_(phase), payload_(payload) {
    begin(view_, phase_, payload_);
  }

  SCAL_TRACE_D ~ScopedSpan() { end(view_, phase_, payload_); }
#else
  SCAL_TRACE_D ScopedSpan(const BufferView&, uint32_t, int32_t = 0) {}
  SCAL_TRACE_D ~ScopedSpan() {}
#endif
  ScopedSpan(const ScopedSpan&) = delete;
  ScopedSpan& operator=(const ScopedSpan&) = delete;
};

// Fixed 48-byte little-endian binary header for raw trace dumps consumed by scripts/trace_analyze.py.
struct BinHeader {
  char magic[8];
  uint32_t version;
  uint32_t rank;
  uint32_t cta_offset;
  uint32_t ctas;
  uint32_t warps_per_cta;
  uint32_t capacity;
  uint32_t num_phase_names;
  uint32_t num_warp_names;
  uint64_t reserved;
};
static_assert(sizeof(BinHeader) == 48, "scal::trace::BinHeader must be 48 bytes");

#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
// Zero-STL host raw binary trace writer (<cstdio> only).
inline bool write_bin(const char* path, const Event* events, const uint32_t* counts, uint32_t ctas,
                      uint32_t warps_per_cta, uint32_t capacity, uint32_t rank = 0u, uint32_t cta_offset = 0u,
                      const char* const* phase_names = nullptr, uint32_t num_phase_names = 0u,
                      const char* const* warp_names = nullptr, uint32_t num_warp_names = 0u) {
  if (!path || !events || !counts || ctas == 0u || warps_per_cta == 0u || capacity == 0u) return false;
  std::FILE* fp = std::fopen(path, "wb");
  if (!fp) return false;

  BinHeader hdr{};
  std::memcpy(hdr.magic, "SCALTR01", 8);
  hdr.version = 1u;
  hdr.rank = rank;
  hdr.cta_offset = cta_offset;
  hdr.ctas = ctas;
  hdr.warps_per_cta = warps_per_cta;
  hdr.capacity = capacity;
  hdr.num_phase_names = phase_names ? num_phase_names : 0u;
  hdr.num_warp_names = warp_names ? num_warp_names : 0u;
  hdr.reserved = 0ull;

  bool ok = (std::fwrite(&hdr, sizeof(hdr), 1, fp) == 1);
  auto write_names = [&](const char* const* names, uint32_t n) {
    for (uint32_t i = 0u; ok && i < n; ++i) {
      const char* s = names[i] ? names[i] : "";
      const size_t raw_len = std::strlen(s);
      const uint16_t len = static_cast<uint16_t>(raw_len > 65535u ? 65535u : raw_len);
      ok = (std::fwrite(&len, sizeof(len), 1, fp) == 1) && (len == 0u || std::fwrite(s, 1, len, fp) == len);
    }
  };
  write_names(phase_names, hdr.num_phase_names);
  write_names(warp_names, hdr.num_warp_names);

  const size_t tracks = static_cast<size_t>(ctas) * warps_per_cta;
  if (ok) ok = (std::fwrite(counts, sizeof(uint32_t), tracks, fp) == tracks);
  if (ok) ok = (std::fwrite(events, sizeof(Event), tracks * capacity, fp) == tracks * capacity);

  const bool closed = (std::fclose(fp) == 0);
  return ok && closed;
}
#endif

}  // namespace scal::trace

namespace scal {
#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
using trace_write_bin_event_t = trace::Event;
inline bool trace_write_bin(const char* path, const trace::Event* events, const uint32_t* counts, uint32_t ctas,
                            uint32_t warps_per_cta, uint32_t capacity, uint32_t rank = 0u, uint32_t cta_offset = 0u,
                            const char* const* phase_names = nullptr, uint32_t num_phase_names = 0u,
                            const char* const* warp_names = nullptr, uint32_t num_warp_names = 0u) {
  return trace::write_bin(path, events, counts, ctas, warps_per_cta, capacity, rank, cta_offset, phase_names,
                          num_phase_names, warp_names, num_warp_names);
}
#endif
}  // namespace scal

// Optional zero-ABI-change static TU recorder helper.
// Declares <name>_view() (device) and <name>_reset() / <name>_copy() (host).
#if SCAL_TRACE && defined(__CUDACC__)
#define SCAL_TRACE_DECLARE_STATIC_RECORDER(name, ctas, warps_per_cta, capacity)                                       \
  namespace name##_scal_trace_detail {                                                                                \
    inline constexpr uint32_t kCtas = static_cast<uint32_t>(ctas);                                                    \
    inline constexpr uint32_t kWarps = static_cast<uint32_t>(warps_per_cta);                                          \
    inline constexpr uint32_t kCap = static_cast<uint32_t>(capacity);                                                 \
    inline constexpr uint32_t kTracks = kCtas * kWarps;                                                               \
    static __device__ bool g_enabled = false;                                                                         \
    static __device__ uint32_t g_cta_offset = 0u;                                                                     \
    static __device__ uint32_t g_counts[kTracks];                                                                     \
    static __device__ ::scal::trace::Event g_events[static_cast<size_t>(kTracks) * kCap];                             \
  }                                                                                                                   \
  [[maybe_unused]] __device__ __forceinline__ ::scal::trace::BufferView name##_view() {                               \
    return ::scal::trace::BufferView{name##_scal_trace_detail::g_events,     name##_scal_trace_detail::g_counts,      \
                                     name##_scal_trace_detail::g_cta_offset, name##_scal_trace_detail::kCtas,         \
                                     name##_scal_trace_detail::kWarps,       name##_scal_trace_detail::kCap,          \
                                     name##_scal_trace_detail::g_enabled};                                            \
  }                                                                                                                   \
  [[maybe_unused]] static inline cudaError_t name##_reset(uint32_t cta_offset = 0u) {                                 \
    void* counts = nullptr;                                                                                           \
    cudaError_t err = cudaGetSymbolAddress(&counts, name##_scal_trace_detail::g_counts);                              \
    if (err != cudaSuccess) return err;                                                                               \
    err = cudaMemset(counts, 0, sizeof(name##_scal_trace_detail::g_counts));                                          \
    if (err != cudaSuccess) return err;                                                                               \
    err = cudaMemcpyToSymbol(name##_scal_trace_detail::g_cta_offset, &cta_offset, sizeof(cta_offset));                \
    if (err != cudaSuccess) return err;                                                                               \
    bool enabled = true;                                                                                              \
    return cudaMemcpyToSymbol(name##_scal_trace_detail::g_enabled, &enabled, sizeof(enabled));                        \
  }                                                                                                                   \
  [[maybe_unused]] static inline cudaError_t name##_copy(::scal::trace::Event* events, size_t events_bytes,           \
                                                         uint32_t* counts, size_t counts_bytes) {                     \
    if (!events || !counts || events_bytes < sizeof(name##_scal_trace_detail::g_events) ||                            \
        counts_bytes < sizeof(name##_scal_trace_detail::g_counts)) {                                                  \
      return cudaErrorInvalidValue;                                                                                   \
    }                                                                                                                 \
    bool enabled = false;                                                                                             \
    cudaError_t err = cudaMemcpyToSymbol(name##_scal_trace_detail::g_enabled, &enabled, sizeof(enabled));             \
    if (err != cudaSuccess) return err;                                                                               \
    err =                                                                                                             \
        cudaMemcpyFromSymbol(counts, name##_scal_trace_detail::g_counts, sizeof(name##_scal_trace_detail::g_counts)); \
    if (err != cudaSuccess) return err;                                                                               \
    return cudaMemcpyFromSymbol(events, name##_scal_trace_detail::g_events,                                           \
                                sizeof(name##_scal_trace_detail::g_events));                                          \
  }
#elif SCAL_TRACE && defined(__HIPCC__)
#define SCAL_TRACE_DECLARE_STATIC_RECORDER(name, ctas, warps_per_cta, capacity)                                     \
  namespace name##_scal_trace_detail {                                                                              \
    inline constexpr uint32_t kCtas = static_cast<uint32_t>(ctas);                                                  \
    inline constexpr uint32_t kWarps = static_cast<uint32_t>(warps_per_cta);                                        \
    inline constexpr uint32_t kCap = static_cast<uint32_t>(capacity);                                               \
    inline constexpr uint32_t kTracks = kCtas * kWarps;                                                             \
    static __device__ bool g_enabled = false;                                                                       \
    static __device__ uint32_t g_cta_offset = 0u;                                                                   \
    static __device__ uint32_t g_counts[kTracks];                                                                   \
    static __device__ ::scal::trace::Event g_events[static_cast<size_t>(kTracks) * kCap];                           \
  }                                                                                                                 \
  [[maybe_unused]] __device__ __forceinline__ ::scal::trace::BufferView name##_view() {                             \
    return ::scal::trace::BufferView{name##_scal_trace_detail::g_events,     name##_scal_trace_detail::g_counts,    \
                                     name##_scal_trace_detail::g_cta_offset, name##_scal_trace_detail::kCtas,       \
                                     name##_scal_trace_detail::kWarps,       name##_scal_trace_detail::kCap,        \
                                     name##_scal_trace_detail::g_enabled};                                          \
  }                                                                                                                 \
  [[maybe_unused]] static inline hipError_t name##_reset(uint32_t cta_offset = 0u) {                                \
    void* counts = nullptr;                                                                                         \
    hipError_t err = hipGetSymbolAddress(&counts, HIP_SYMBOL(name##_scal_trace_detail::g_counts));                  \
    if (err != hipSuccess) return err;                                                                              \
    err = hipMemset(counts, 0, sizeof(name##_scal_trace_detail::g_counts));                                         \
    if (err != hipSuccess) return err;                                                                              \
    err = hipMemcpyToSymbol(HIP_SYMBOL(name##_scal_trace_detail::g_cta_offset), &cta_offset, sizeof(cta_offset));   \
    if (err != hipSuccess) return err;                                                                              \
    bool enabled = true;                                                                                            \
    return hipMemcpyToSymbol(HIP_SYMBOL(name##_scal_trace_detail::g_enabled), &enabled, sizeof(enabled));           \
  }                                                                                                                 \
  [[maybe_unused]] static inline hipError_t name##_copy(::scal::trace::Event* events, size_t events_bytes,          \
                                                        uint32_t* counts, size_t counts_bytes) {                    \
    if (!events || !counts || events_bytes < sizeof(name##_scal_trace_detail::g_events) ||                          \
        counts_bytes < sizeof(name##_scal_trace_detail::g_counts)) {                                                \
      return hipErrorInvalidValue;                                                                                  \
    }                                                                                                               \
    bool enabled = false;                                                                                           \
    hipError_t err = hipMemcpyToSymbol(HIP_SYMBOL(name##_scal_trace_detail::g_enabled), &enabled, sizeof(enabled)); \
    if (err != hipSuccess) return err;                                                                              \
    err = hipMemcpyFromSymbol(counts, HIP_SYMBOL(name##_scal_trace_detail::g_counts),                               \
                              sizeof(name##_scal_trace_detail::g_counts));                                          \
    if (err != hipSuccess) return err;                                                                              \
    return hipMemcpyFromSymbol(events, HIP_SYMBOL(name##_scal_trace_detail::g_events),                              \
                               sizeof(name##_scal_trace_detail::g_events));                                         \
  }
#else
#define SCAL_TRACE_DECLARE_STATIC_RECORDER(name, ctas, warps_per_cta, capacity)                                 \
  [[maybe_unused]] SCAL_TRACE_D ::scal::trace::BufferView name##_view() { return ::scal::trace::BufferView{}; } \
  [[maybe_unused]] static inline int name##_reset(uint32_t = 0u) { return 0; }                                  \
  [[maybe_unused]] static inline int name##_copy(::scal::trace::Event*, size_t, uint32_t*, size_t) { return 0; }
#endif

#endif  // SCAL_TRACE_HPP_
