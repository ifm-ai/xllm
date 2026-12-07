#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/util/BFloat16.h>
#include <c10/util/Half.h>
#include <c10/util/MaybeOwned.h>
#include <cuda_fp16.h>
#include <torch/torch.h>

#include <cstdint>
#include <tuple>
#include <type_traits>

#include "cuda_utils.cuh"
#include "ops/cema_sequential_scan.h"

namespace xllm {
namespace ops {

namespace {

constexpr int kNumThreads = 128;
constexpr int64_t kMaxN = 32;
// Tiles of steps in shared memory; kStages - 2 are in flight.
constexpr int kStages = 4;
// Outputs are summed over the lanes of a channel every kSubSteps steps, and the
// backward sums the gradient terms in float over kSubSteps steps, then in double.
constexpr int kSubSteps = 16;
// With few lanes, L is split into at most kMaxSegments segments of at least
// kSplitMinSteps steps, a multiple of kSegmentAlign.
constexpr int64_t kSplitMinSteps = 512;
constexpr int64_t kSegmentAlign = 256;
constexpr int64_t kMaxSegments = 128;

// Segment s covers steps [s * steps, min((s + 1) * steps, L)).
struct Segments {
  int64_t count;
  int64_t steps;
};

template <typename T>
struct Elem;

template <>
struct Elem<float> {
  using Bits = uint32_t;
  static __device__ __forceinline__ float ToFloat(Bits v) { return __uint_as_float(v); }
  static __device__ __forceinline__ Bits FromFloat(float v) { return __float_as_uint(v); }
};

template <>
struct Elem<at::BFloat16> {
  using Bits = uint16_t;
  static __device__ __forceinline__ float ToFloat(Bits v) {
    return __uint_as_float(static_cast<uint32_t>(v) << 16);
  }
  static __device__ __forceinline__ Bits FromFloat(float v) { return at::BFloat16(v).x; }
};

template <>
struct Elem<at::Half> {
  using Bits = uint16_t;
  static __device__ __forceinline__ float ToFloat(Bits v) {
    return __half2float(__ushort_as_half(v));
  }
  static __device__ __forceinline__ Bits FromFloat(float v) { return at::Half(v).x; }
};

// TS bos bytes from shared memory.
template <int TS>
struct MaskChunk {
  union {
    uint2 vec[TS / 8];
    uint8_t elem[TS];
  };

  __device__ __forceinline__ void Read(const uint8_t* src) {
#pragma unroll
    for (int v = 0; v < TS / 8; ++v) vec[v] = reinterpret_cast<const uint2*>(src)[v];
  }

  __device__ __forceinline__ bool Any() const {
    uint32_t m = 0;
#pragma unroll
    for (int v = 0; v < TS / 8; ++v) m |= vec[v].x | vec[v].y;
    return m != 0;
  }

  __device__ __forceinline__ bool operator[](int k) const { return elem[k] != 0; }
};

// Coefficients of the states n = g * NC + j of group g; states n >= N are zero.
template <int NC>
struct Coeffs {
  float qr[NC], qi[NC], p[NC], gr[NC], gi[NC];

  __device__ __forceinline__ void Load(const float* p_data, const float2* q_data,
                                       const float2* gamma_data, int64_t d, int64_t N, int g) {
#pragma unroll
    for (int j = 0; j < NC; ++j) {
      const int64_t n = g * NC + j;
      const bool valid = n < N;
      const float2 qv = valid ? q_data[d * N + n] : make_float2(0.f, 0.f);
      const float2 gv = valid ? gamma_data[d * N + n] : make_float2(0.f, 0.f);
      qr[j] = qv.x;
      qi[j] = qv.y;
      gr[j] = gv.x;
      gi[j] = gv.y;
      p[j] = valid ? p_data[d * N + n] : 0.f;
    }
  }
};

// States n = g * NC + j at src[n * stride], zero if src is null.
template <int NC>
__device__ __forceinline__ void LoadStates(const float2* src, int64_t stride, int64_t N, int g,
                                           float (&hr)[NC], float (&hi)[NC]) {
#pragma unroll
  for (int j = 0; j < NC; ++j) {
    const int64_t n = g * NC + j;
    const float2 v = src != nullptr && n < N ? src[n * stride] : make_float2(0.f, 0.f);
    hr[j] = v.x;
    hi[j] = v.y;
  }
}

template <int NC>
__device__ __forceinline__ void StoreStates(float2* dst, int64_t stride, int64_t N, int g,
                                            const float (&hr)[NC], const float (&hi)[NC]) {
#pragma unroll
  for (int j = 0; j < NC; ++j) {
    const int64_t n = g * NC + j;
    if (n < N) dst[n * stride] = make_float2(hr[j], hi[j]);
  }
}

template <int NC>
__device__ __forceinline__ void ResetStates(float (&hr)[NC], float (&hi)[NC]) {
#pragma unroll
  for (int j = 0; j < NC; ++j) {
    hr[j] = 0.f;
    hi[j] = 0.f;
  }
}

// h = q * h + p * x.
template <int NC>
__device__ __forceinline__ void Advance(const Coeffs<NC>& c, float x, float (&hr)[NC],
                                        float (&hi)[NC]) {
#pragma unroll
  for (int j = 0; j < NC; ++j) {
    const float r = fmaf(c.qr[j], hr[j], fmaf(-c.qi[j], hi[j], c.p[j] * x));
    hi[j] = fmaf(c.qr[j], hi[j], c.qi[j] * hr[j]);
    hr[j] = r;
  }
}

// acc plus the group's share of y = sum_n Re(gamma_n * h_n).
template <int NC>
__device__ __forceinline__ float Output(const Coeffs<NC>& c, const float (&hr)[NC],
                                        const float (&hi)[NC], float acc) {
#pragma unroll
  for (int j = 0; j < NC; ++j) acc = fmaf(c.gr[j], hr[j], fmaf(-c.gi[j], hi[j], acc));
  return acc;
}

// h = a * h + b with the group's states of a and b at n * stride.
template <int NC>
__device__ __forceinline__ void Compose(const float2* a, const float2* b, int64_t stride,
                                        int64_t N, int g, float (&hr)[NC], float (&hi)[NC]) {
#pragma unroll
  for (int j = 0; j < NC; ++j) {
    const int64_t n = g * NC + j;
    if (n < N) {
      const float2 av = a[n * stride];
      const float2 bv = b[n * stride];
      const float r = fmaf(av.x, hr[j], fmaf(-av.y, hi[j], bv.x));
      hi[j] = fmaf(av.x, hi[j], fmaf(av.y, hr[j], bv.y));
      hr[j] = r;
    }
  }
}

// (qr + i * qi)^n by squaring in double.
__device__ __forceinline__ double2 PowD(float qr, float qi, int64_t n) {
  double ar = qr, ai = qi, rr = 1.0, ri = 0.0;
  for (; n > 0; n >>= 1) {
    if (n & 1) {
      const double t = rr * ar - ri * ai;
      ri = rr * ai + ri * ar;
      rr = t;
    }
    const double t = ar * ar - ai * ai;
    ai = 2.0 * ar * ai;
    ar = t;
  }
  return make_double2(rr, ri);
}

__device__ __forceinline__ float2 Pow(float qr, float qi, int64_t n) {
  const double2 r = PowD(qr, qi, n);
  return make_float2(static_cast<float>(r.x), static_cast<float>(r.y));
}

// q^k and k q^(k - 1) for k >= 1.
__device__ __forceinline__ void PowPair(float qr, float qi, int64_t k, float2& qk, float2& kqk) {
  const double2 a = PowD(qr, qi, k - 1);
  qk = make_float2(static_cast<float>(a.x * qr - a.y * qi),
                   static_cast<float>(a.x * qi + a.y * qr));
  kqk = make_float2(static_cast<float>(k * a.x), static_cast<float>(k * a.y));
}

__device__ __forceinline__ float2 CMul(float2 a, float2 b) {
  return make_float2(fmaf(a.x, b.x, -a.y * b.y), fmaf(a.x, b.y, a.y * b.x));
}

__device__ __forceinline__ float2 CAdd(float2 a, float2 b) {
  return make_float2(a.x + b.x, a.y + b.y);
}

// Sums v over the G lanes of a channel by even and odd halves: lane g ends with
// the sums of steps j * G + Reversed<G>(g) in v[j], j < TS / G.
template <int G, int TS, int O = G / 2>
struct ReduceScatter {
  static __device__ __forceinline__ void Run(float (&v)[TS], int g) {
    constexpr int kHalf = TS * O / G;
    const bool upper = (g & O) != 0;
#pragma unroll
    for (int i = 0; i < kHalf; ++i) {
      const float send = upper ? v[2 * i] : v[2 * i + 1];
      const float keep = upper ? v[2 * i + 1] : v[2 * i];
      v[i] = keep + __shfl_xor_sync(0xffffffffu, send, O);
    }
    ReduceScatter<G, TS, O / 2>::Run(v, g);
  }
};

template <int G, int TS>
struct ReduceScatter<G, TS, 0> {
  static __device__ __forceinline__ void Run(float (&)[TS], int) {}
};

// g with its log2(G) bits reversed.
template <int G>
__device__ __forceinline__ int Reversed(int g) {
  int r = 0;
#pragma unroll
  for (int o = G / 2, b = 1; o > 0; o /= 2, b *= 2) r |= (g & o) != 0 ? b : 0;
  return r;
}

// Copies src_bytes of src and zero-fills the rest of the kBytes.
template <int kBytes>
__device__ __forceinline__ void CopyAsync(void* dst, const void* src, int src_bytes) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
  if constexpr (kBytes == 16) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(s), "l"(src),
                 "r"(src_bytes)
                 : "memory");
  } else {
    asm volatile("cp.async.ca.shared.global [%0], [%1], %2, %3;" ::"r"(s), "l"(src),
                 "n"(kBytes), "r"(src_bytes)
                 : "memory");
  }
}

// kBytes of shared memory at src in the low words.
template <int kBytes>
__device__ __forceinline__ uint4 ReadShared(const void* src) {
  if constexpr (kBytes == 16) {
    return *reinterpret_cast<const uint4*>(src);
  } else if constexpr (kBytes == 8) {
    const uint2 v = *reinterpret_cast<const uint2*>(src);
    return make_uint4(v.x, v.y, 0u, 0u);
  } else {
    return make_uint4(*reinterpret_cast<const uint32_t*>(src), 0u, 0u, 0u);
  }
}

// Stores the low kBytes of v to dst.
template <int kBytes>
__device__ __forceinline__ void StoreGlobal(void* dst, uint4 v) {
  if constexpr (kBytes == 16) {
    asm volatile("st.global.v4.b32 [%0], {%1, %2, %3, %4};" ::"l"(dst), "r"(v.x), "r"(v.y),
                 "r"(v.z), "r"(v.w));
  } else if constexpr (kBytes == 8) {
    asm volatile("st.global.v2.b32 [%0], {%1, %2};" ::"l"(dst), "r"(v.x), "r"(v.y));
  } else {
    *reinterpret_cast<uint32_t*>(dst) = v.x;
  }
}

__device__ __forceinline__ void CommitCopies() {
  asm volatile("cp.async.commit_group;" ::: "memory");
}

// Waits until at most kPending committed groups are in flight.
template <int kPending>
__device__ __forceinline__ void WaitCopies() {
  asm volatile("cp.async.wait_group %0;" ::"n"(kPending) : "memory");
}

// Steps [t0, t0 + TS) of channels [d0, d0 + CW) of a [L, D] matrix, zero from
// step te or channel D, moved by the lanes of a warp. With vec (rows of D
// elements in 16-byte aligned chunks), as pieces of min(16 bytes, a row), the
// loads asynchronously.
template <typename T, int TS, int CW>
struct WarpTile {
  using Bits = typename Elem<T>::Bits;
  static constexpr int kPiece = CW * sizeof(Bits) < 16 ? CW * sizeof(Bits) : 16;
  static constexpr int kPieceElems = kPiece / sizeof(Bits);
  static constexpr int kRowPieces = CW / kPieceElems;
  static constexpr int kPieces = TS * kRowPieces;
  // Lane l moves piece l % kRowPieces of rows l / kRowPieces + r * kPassRows.
  static constexpr int kPassRows = 32 / kRowPieces;
  static constexpr int kPasses = (kPieces + 31) / 32;
  alignas(16) Bits v[TS][CW];

  __device__ __forceinline__ void Load(const Bits* mat, int64_t D, int64_t d0, int64_t t0,
                                       int64_t te, bool vec, int lane) {
    if (vec) {
      const int k = lane / kRowPieces;
      const int col = lane % kRowPieces * kPieceElems;
      const bool col_ok = d0 + col < D;
      const Bits* src = mat + (t0 + k) * D + d0 + col;
#pragma unroll
      for (int r = 0; r < kPasses; ++r) {
        if (kPieces % 32 == 0 || r * 32 + lane < kPieces) {
          const bool valid = col_ok && t0 + k + r * kPassRows < te;
          CopyAsync<kPiece>(&v[k + r * kPassRows][col], valid ? src + r * kPassRows * D : mat,
                            valid ? kPiece : 0);
        }
      }
    } else {
#pragma unroll 8
      for (int r = 0; r < TS * CW / 32; ++r) {
        const int k = (r * 32 + lane) / CW;
        const int col = lane % CW;
        v[k][col] = t0 + k < te && d0 + col < D ? __ldg(mat + (t0 + k) * D + d0 + col) : Bits(0);
      }
    }
  }

  __device__ __forceinline__ void Store(Bits* mat, int64_t D, int64_t d0, int64_t t0, int64_t te,
                                        bool vec, int lane) const {
    if (vec) {
      const int k = lane / kRowPieces;
      const int col = lane % kRowPieces * kPieceElems;
      const bool col_ok = d0 + col < D;
      Bits* dst = mat + (t0 + k) * D + d0 + col;
      uint4 pieces[kPasses];
#pragma unroll
      for (int r = 0; r < kPasses; ++r) pieces[r] = ReadShared<kPiece>(&v[k + r * kPassRows][col]);
#pragma unroll
      for (int r = 0; r < kPasses; ++r) {
        if ((kPieces % 32 == 0 || r * 32 + lane < kPieces) && col_ok &&
            t0 + k + r * kPassRows < te) {
          StoreGlobal<kPiece>(dst + r * kPassRows * D, pieces[r]);
        }
      }
    } else {
#pragma unroll 8
      for (int r = 0; r < TS * CW / 32; ++r) {
        const int k = (r * 32 + lane) / CW;
        const int col = lane % CW;
        if (t0 + k < te && d0 + col < D) mat[(t0 + k) * D + d0 + col] = v[k][col];
      }
    }
  }
};

// Lane l of warp w handles channel d0 + l / G of one b, d0 = the block's first
// channel + w * CW, with the states of group l % G. Lanes past D are clamped and
// still take part in the shuffles.
template <int G>
struct Lane {
  static constexpr int CW = 32 / G;
  static constexpr int CH = kNumThreads / G;
  int lane, c, g;
  int64_t b, d0, d;
  bool active;

  __device__ __forceinline__ explicit Lane(int64_t D) {
    lane = threadIdx.x % 32;
    c = lane / G;
    g = lane % G;
    const int64_t col_blocks = (D + CH - 1) / CH;
    b = blockIdx.x / col_blocks;
    d0 = blockIdx.x % col_blocks * CH + threadIdx.x / 32 * CW;
    active = d0 + c < D;
    d = active ? d0 + c : D - 1;
  }
};

// A lane's K bytes of TS bos bytes of a row from t0, zero past L, kept apart
// until stored.
template <int TS>
struct BosBytes {
  static constexpr int K = TS >= 32 ? TS / 32 : 1;
  uint32_t v[K];

  __device__ __forceinline__ void Load(const bool* row, int64_t t0, int64_t L, int lane) {
    const uint8_t* src = reinterpret_cast<const uint8_t*>(row);
#pragma unroll
    for (int i = 0; i < K; ++i) {
      const int k = lane * K + i;
      v[i] = row != nullptr && k < TS && t0 + k < L ? __ldg(src + t0 + k) : 0;
    }
  }

  // Whether the warp's bytes have a bos.
  __device__ __forceinline__ bool Any() const {
    uint32_t m = 0;
#pragma unroll
    for (int i = 0; i < K; ++i) m |= v[i];
    return __any_sync(0xffffffffu, m != 0);
  }

  __device__ __forceinline__ void Put(uint8_t* dst, int lane) const {
    if constexpr (K == 2) {
      reinterpret_cast<uint16_t*>(dst)[lane] = static_cast<uint16_t>(v[0] | v[1] << 8);
    } else if (lane < TS) {
      dst[lane] = static_cast<uint8_t>(v[0]);
    }
  }
};

// Lane g's sums v from ReduceScatter of channel c into rows of K steps.
template <typename T, int G, int K, int CW>
__device__ __forceinline__ void PutShare(typename Elem<T>::Bits (*rows)[CW], const float (&v)[K],
                                         int g, int c) {
  const int r = Reversed<G>(g);
#pragma unroll
  for (int j = 0; j < K / G; ++j) rows[j * G + r][c] = Elem<T>::FromFloat(v[j]);
}


// Per warp: input tiles in kStages stages and bos bytes.
template <typename T, int G, int TS>
struct SegSmem {
  WarpTile<T, TS, 32 / G> tiles[kNumThreads / 32][kStages];
  alignas(16) uint8_t bos[kNumThreads / 32][2][TS];
};

// Per warp: x in kStages stages, y in 2, and bos bytes.
template <typename T, int G, int TS>
struct FwdSmem {
  WarpTile<T, TS, 32 / G> tiles[kNumThreads / 32][kStages];
  WarpTile<T, TS, 32 / G> out[kNumThreads / 32][2];
  alignas(16) uint8_t bos[kNumThreads / 32][2][TS];
};

// Each warp moves its own tiles of TS steps: x loaded kStages - 2 tiles ahead,
// y (summed over the lanes of a channel by shuffles every K steps) into one of
// two output tiles, stored after the next tile is waited for. With residual,
// lane 0 of a channel starts its sum from x. Without kSplit there is one
// segment; with it, segment s starts from h0 carried through segments [0, s) by
// their (decay, state) pairs.
template <typename T, int NC, int G, int TS, bool kSplit>
__global__ void __launch_bounds__(kNumThreads, 1) CEMASequentialFwdKernel(
    int64_t B, int64_t D, int64_t N, int64_t L, Segments segs, bool vec, bool residual,
    const T* __restrict__ x, const float* __restrict__ p, const float2* __restrict__ q,
    const float2* __restrict__ gamma, const bool* __restrict__ bos_mask,
    const float2* __restrict__ h0, const float2* __restrict__ seg_decay,
    const float2* __restrict__ seg_state, T* __restrict__ y, float2* __restrict__ h_last) {
  using Bits = typename Elem<T>::Bits;
  constexpr int CW = 32 / G;
  // Steps between sums over the lanes of a channel.
  constexpr int K = G <= 2 ? kSubSteps : TS;
  extern __shared__ uint4 smem[];
  const Lane<G> ln(D);
  if (ln.d0 >= D) return;
  auto& tiles = reinterpret_cast<FwdSmem<T, G, TS>*>(smem)->tiles[threadIdx.x / 32];
  auto& out = reinterpret_cast<FwdSmem<T, G, TS>*>(smem)->out[threadIdx.x / 32];
  auto& bos = reinterpret_cast<FwdSmem<T, G, TS>*>(smem)->bos[threadIdx.x / 32];

  const int64_t seg = kSplit ? blockIdx.y : 0;
  const int64_t tb = seg * segs.steps;
  const int64_t te = kSplit && tb + segs.steps < L ? tb + segs.steps : L;

  Coeffs<NC> c;
  c.Load(p, q, gamma, ln.d, N, ln.g);
  float hr[NC], hi[NC];
  LoadStates(h0 == nullptr ? nullptr : h0 + (ln.b * D + ln.d) * N, 1, N, ln.g, hr, hi);
  for (int64_t s = 0; s < seg; ++s) {
    const int64_t i = (s * B + ln.b) * N * D + ln.d;
    Compose(seg_decay + i, seg_state + i, D, N, ln.g, hr, hi);
  }
  const float rx = residual && ln.g == 0 ? 1.f : 0.f;

  const Bits* x_mat = reinterpret_cast<const Bits*>(x) + ln.b * L * D;
  Bits* y_mat = reinterpret_cast<Bits*>(y) + ln.b * L * D;
  const bool* bos_row = bos_mask == nullptr ? nullptr : bos_mask + ln.b * L;

  const int64_t num_tiles = (te - tb + TS - 1) / TS;
#pragma unroll
  for (int i = 0; i < kStages - 2; ++i) {
    if (i < num_tiles) tiles[i].Load(x_mat, D, ln.d0, tb + i * TS, te, vec, ln.lane);
    CommitCopies();
  }
  BosBytes<TS> bos_next;
  bos_next.Load(bos_row, tb, te, ln.lane);
  for (int64_t i = 0; i < num_tiles; ++i) {
    const int64_t t0 = tb + i * TS;
    const bool any_bos = bos_next.Any();
    if (any_bos) bos_next.Put(bos[i % 2], ln.lane);
    WaitCopies<kStages - 3>();
    __syncwarp();
    if (i > 0) out[(i - 1) % 2].Store(y_mat, D, ln.d0, t0 - TS, te, vec, ln.lane);
    if (i + kStages - 2 < num_tiles) {
      tiles[(i + kStages - 2) % kStages].Load(x_mat, D, ln.d0, t0 + (kStages - 2) * TS, te, vec,
                                              ln.lane);
    }
    CommitCopies();
    if (t0 + TS < te) bos_next.Load(bos_row, t0 + TS, te, ln.lane);
    const Bits(&xt)[TS][CW] = tiles[i % kStages].v;
    Bits(&yt)[TS][CW] = out[i % 2].v;
    if (t0 + TS <= te && !any_bos) {
#pragma unroll
      for (int k0 = 0; k0 < TS; k0 += K) {
        float yv[K];
#pragma unroll
        for (int k = 0; k < K; ++k) {
          const float xv = Elem<T>::ToFloat(xt[k0 + k][ln.c]);
          Advance(c, xv, hr, hi);
          yv[k] = Output(c, hr, hi, rx * xv);
        }
        ReduceScatter<G, K>::Run(yv, ln.g);
        PutShare<T, G, K, CW>(yt + k0, yv, ln.g, ln.c);
      }
    } else {
      const int64_t steps = te - t0;
#pragma unroll 1
      for (int k0 = 0; k0 < TS; k0 += K) {
        MaskChunk<K> bc;
        bc.Read(bos[i % 2] + k0);
        float yv[K];
#pragma unroll
        for (int k = 0; k < K; ++k) {
          yv[k] = 0.f;
          if (k0 + k < steps) {
            if (any_bos && bc[k]) ResetStates(hr, hi);
            const float xv = Elem<T>::ToFloat(xt[k0 + k][ln.c]);
            Advance(c, xv, hr, hi);
            yv[k] = Output(c, hr, hi, rx * xv);
          }
        }
        ReduceScatter<G, K>::Run(yv, ln.g);
        PutShare<T, G, K, CW>(yt + k0, yv, ln.g, ln.c);
      }
    }
  }
  __syncwarp();
  out[(num_tiles - 1) % 2].Store(y_mat, D, ln.d0, tb + (num_tiles - 1) * TS, te, vec, ln.lane);
  if (ln.active && te == L) StoreStates(h_last + (ln.b * D + ln.d) * N, 1, N, ln.g, hr, hi);
}

// For each segment s but the last: the state at its end from a zero start, and
// the decay over it, q^steps or 0 if a bos resets the state. Same tiles as the
// forward.
template <typename T, int NC, int G, int TS>
__global__ void __launch_bounds__(kNumThreads, 1) CEMASequentialFwdSegmentKernel(
    int64_t B, int64_t D, int64_t N, int64_t L, Segments segs, bool vec,
    const T* __restrict__ x, const float* __restrict__ p, const float2* __restrict__ q,
    const float2* __restrict__ gamma, const bool* __restrict__ bos_mask,
    float2* __restrict__ seg_decay, float2* __restrict__ seg_state) {
  using Bits = typename Elem<T>::Bits;
  constexpr int CW = 32 / G;
  extern __shared__ uint4 smem[];
  const Lane<G> ln(D);
  if (ln.d0 >= D) return;
  auto& tiles = reinterpret_cast<SegSmem<T, G, TS>*>(smem)->tiles[threadIdx.x / 32];
  auto& bos = reinterpret_cast<SegSmem<T, G, TS>*>(smem)->bos[threadIdx.x / 32];
  const int64_t seg = blockIdx.y;

  Coeffs<NC> c;
  c.Load(p, q, gamma, ln.d, N, ln.g);
  float hr[NC], hi[NC];
  ResetStates(hr, hi);
  const Bits* x_mat = reinterpret_cast<const Bits*>(x) + ln.b * L * D;
  const bool* bos_row = bos_mask == nullptr ? nullptr : bos_mask + ln.b * L;
  const int64_t tb = seg * segs.steps;
  const int64_t te = tb + segs.steps;

  const int64_t num_tiles = segs.steps / TS;
#pragma unroll
  for (int i = 0; i < kStages - 2; ++i) {
    tiles[i].Load(x_mat, D, ln.d0, tb + i * TS, te, vec, ln.lane);
    CommitCopies();
  }
  bool reset = false;
  BosBytes<TS> bos_next;
  bos_next.Load(bos_row, tb, te, ln.lane);
  for (int64_t i = 0; i < num_tiles; ++i) {
    const int64_t t0 = tb + i * TS;
    const bool any_bos = bos_next.Any();
    if (any_bos) bos_next.Put(bos[i % 2], ln.lane);
    WaitCopies<kStages - 3>();
    __syncwarp();
    if (i + kStages - 2 < num_tiles) {
      tiles[(i + kStages - 2) % kStages].Load(x_mat, D, ln.d0, t0 + (kStages - 2) * TS, te, vec,
                                              ln.lane);
    }
    CommitCopies();
    if (t0 + TS < te) bos_next.Load(bos_row, t0 + TS, te, ln.lane);
    const Bits(&tile)[TS][CW] = tiles[i % kStages].v;
    if (!any_bos) {
#pragma unroll
      for (int k = 0; k < TS; ++k) Advance(c, Elem<T>::ToFloat(tile[k][ln.c]), hr, hi);
    } else {
      reset = true;
      MaskChunk<TS> bc;
      bc.Read(bos[i % 2]);
#pragma unroll
      for (int k = 0; k < TS; ++k) {
        if (bc[k]) ResetStates(hr, hi);
        Advance(c, Elem<T>::ToFloat(tile[k][ln.c]), hr, hi);
      }
    }
  }
  if (!ln.active) return;
  const int64_t i = (seg * B + ln.b) * N * D + ln.d;
  StoreStates(seg_state + i, D, N, ln.g, hr, hi);
#pragma unroll
  for (int j = 0; j < NC; ++j) {
    const int64_t n = ln.g * NC + j;
    if (n < N) {
      seg_decay[i + n * D] = reset ? make_float2(0.f, 0.f) : Pow(c.qr[j], c.qi[j], segs.steps);
    }
  }
}

// Gradient state of a group's states from the steps after the current one. q, p and
// gamma do not change with time, so with mu_s = sum_{t >= s} q^(t - s) dy_t and its
// q-derivative nu_s (both cut at a bos), x_grad and the coefficient gradients follow
// without the forward states. Without kHGrad, (u, v) = (mu, nu) and c.g holds gamma p.
// With it, (u, v) = (q kappa, q nu + kappa) of the next step with kappa = gamma mu
// plus the h_grad term, and m = mu. Float sums over a tile of x mu (x kappa), x nu
// and, with kHGrad, x mu.
template <int NC, bool kHGrad>
struct Adjoint {
  float ur[NC], ui[NC], vr[NC], vi[NC], mr[NC], mi[NC];
  float ar[NC], ai[NC], br[NC], bi[NC], er[NC], ei[NC];

  __device__ __forceinline__ void Reset() {
#pragma unroll
    for (int j = 0; j < NC; ++j) {
      ur[j] = ui[j] = vr[j] = vi[j] = 0.f;
      if constexpr (kHGrad) mr[j] = mi[j] = 0.f;
    }
  }

  __device__ __forceinline__ void ResetSums() {
#pragma unroll
    for (int j = 0; j < NC; ++j) {
      ar[j] = ai[j] = br[j] = bi[j] = 0.f;
      if constexpr (kHGrad) er[j] = ei[j] = 0.f;
    }
  }

  // One step back over x = xv and y_grad = gv; returns acc plus the group's share
  // of x_grad.
  __device__ __forceinline__ float Step(const Coeffs<NC>& c, float xv, float gv, float acc) {
#pragma unroll
    for (int j = 0; j < NC; ++j) {
      if constexpr (!kHGrad) {
        // nu = q nu + mu, mu = q mu + dy, x_grad = sum Re(gamma p mu).
        const float nr = fmaf(c.qr[j], vr[j], fmaf(-c.qi[j], vi[j], ur[j]));
        const float ni = fmaf(c.qr[j], vi[j], fmaf(c.qi[j], vr[j], ui[j]));
        const float m_r = fmaf(c.qr[j], ur[j], fmaf(-c.qi[j], ui[j], gv));
        const float m_i = fmaf(c.qr[j], ui[j], c.qi[j] * ur[j]);
        ur[j] = m_r;
        ui[j] = m_i;
        vr[j] = nr;
        vi[j] = ni;
        acc = fmaf(c.gr[j], m_r, fmaf(-c.gi[j], m_i, acc));
        ar[j] = fmaf(xv, m_r, ar[j]);
        ai[j] = fmaf(xv, m_i, ai[j]);
        br[j] = fmaf(xv, nr, br[j]);
        bi[j] = fmaf(xv, ni, bi[j]);
      } else {
        // kappa = u + gamma dy, nu = v, x_grad = sum p Re(kappa).
        const float kr = fmaf(c.gr[j], gv, ur[j]);
        const float ki = fmaf(c.gi[j], gv, ui[j]);
        acc = fmaf(c.p[j], kr, acc);
        ar[j] = fmaf(xv, kr, ar[j]);
        ai[j] = fmaf(xv, ki, ai[j]);
        br[j] = fmaf(xv, vr[j], br[j]);
        bi[j] = fmaf(xv, vi[j], bi[j]);
        const float m_r = fmaf(c.qr[j], mr[j], fmaf(-c.qi[j], mi[j], gv));
        mi[j] = fmaf(c.qr[j], mi[j], c.qi[j] * mr[j]);
        mr[j] = m_r;
        er[j] = fmaf(xv, mr[j], er[j]);
        ei[j] = fmaf(xv, mi[j], ei[j]);
        const float dr = fmaf(c.qr[j], vr[j], fmaf(-c.qi[j], vi[j], kr));
        vi[j] = fmaf(c.qr[j], vi[j], fmaf(c.qi[j], vr[j], ki));
        vr[j] = dr;
        ur[j] = fmaf(c.qr[j], kr, -c.qi[j] * ki);
        ui[j] = fmaf(c.qr[j], ki, c.qi[j] * kr);
      }
    }
    return acc;
  }
};

// Sums in A of the Adjoint sums.
template <typename A, int NC, bool kHGrad>
struct AdjointTotals {
  A ar[NC], ai[NC], br[NC], bi[NC], er[NC], ei[NC];

  __device__ __forceinline__ void ResetSums() {
#pragma unroll
    for (int j = 0; j < NC; ++j) {
      ar[j] = ai[j] = br[j] = bi[j] = A(0);
      if constexpr (kHGrad) er[j] = ei[j] = A(0);
    }
  }

  // Moves the sums of a into these.
  template <typename S>
  __device__ __forceinline__ void Add(S& a) {
#pragma unroll
    for (int j = 0; j < NC; ++j) {
      ar[j] += a.ar[j];
      ai[j] += a.ai[j];
      br[j] += a.br[j];
      bi[j] += a.bi[j];
      if constexpr (kHGrad) {
        er[j] += a.er[j];
        ei[j] += a.ei[j];
      }
    }
    a.ResetSums();
  }
};

// Per warp: y_grad and x in kStages stages, x_grad in 2, and bos bytes.
template <typename T, int G, int TS>
struct BwdSmem {
  WarpTile<T, TS, 32 / G> tiles[kNumThreads / 32][kStages][2];
  WarpTile<T, TS, 32 / G> out[kNumThreads / 32][2];
  alignas(16) uint8_t bos[kNumThreads / 32][2][TS];
};

// Same lanes and tiles as the forward, from the last tile of the segment back,
// kSubSteps steps at a time. With kSplit, segment s starts from the state
// carried back through segments (s, count) by their local states and
// (q^k, k q^(k - 1)) pairs, seg_buf [4, S - 1, B, N, D]. The p, q and gamma
// gradients are per (segment, b, d, n); segment 0 adds the h0 terms.
template <typename T, int NC, int G, int TS, bool kSplit, bool kHGrad>
__global__ void __launch_bounds__(kNumThreads, 1) CEMASequentialBwdKernel(
    int64_t B, int64_t D, int64_t N, int64_t L, Segments segs, bool vec, bool residual,
    const T* __restrict__ y_grad, const float2* __restrict__ h_grad, const T* __restrict__ x,
    const float* __restrict__ p, const float2* __restrict__ q,
    const float2* __restrict__ gamma, const bool* __restrict__ bos_mask,
    const float2* __restrict__ h0, const float2* __restrict__ seg_buf,
    T* __restrict__ x_grad, double* __restrict__ p_grad, double2* __restrict__ q_grad,
    double2* __restrict__ gamma_grad, float2* __restrict__ h0_grad) {
  using Bits = typename Elem<T>::Bits;
  constexpr int CW = 32 / G;
  extern __shared__ uint4 smem[];
  const Lane<G> ln(D);
  if (ln.d0 >= D) return;
  constexpr int K = kSubSteps;
  auto& tiles = reinterpret_cast<BwdSmem<T, G, TS>*>(smem)->tiles[threadIdx.x / 32];
  auto& out = reinterpret_cast<BwdSmem<T, G, TS>*>(smem)->out[threadIdx.x / 32];
  auto& bos = reinterpret_cast<BwdSmem<T, G, TS>*>(smem)->bos[threadIdx.x / 32];

  const int64_t seg = kSplit ? blockIdx.y : 0;
  const int64_t tb = seg * segs.steps;
  const int64_t te = kSplit && tb + segs.steps < L ? tb + segs.steps : L;

  Coeffs<NC> c;
  c.Load(p, q, gamma, ln.d, N, ln.g);
  Adjoint<NC, kHGrad> a;
  a.Reset();
  if constexpr (kHGrad) {
    // q kappa of the step after the last: conj(h_grad).
    LoadStates(h_grad + (ln.b * D + ln.d) * N, 1, N, ln.g, a.ur, a.ui);
#pragma unroll
    for (int j = 0; j < NC; ++j) a.ui[j] = -a.ui[j];
  }
  if constexpr (kSplit) {
    const int64_t stride = (segs.count - 1) * B * N * D;
    for (int64_t s = segs.count - 1; s > seg; --s) {
      const float2* buf = seg_buf + ((s - 1) * B + ln.b) * N * D + ln.d;
#pragma unroll
      for (int j = 0; j < NC; ++j) {
        const int64_t n = ln.g * NC + j;
        if (n >= N) continue;
        const float2 ml = buf[n * D];
        const float2 nl = buf[stride + n * D];
        const float2 qk = buf[2 * stride + n * D];
        const float2 kq = buf[3 * stride + n * D];
        const float2 u = make_float2(a.ur[j], a.ui[j]);
        const float2 v = make_float2(a.vr[j], a.vi[j]);
        float2 un, vn;
        if constexpr (!kHGrad) {
          un = CAdd(CMul(qk, u), ml);
          vn = CAdd(CAdd(CMul(qk, v), CMul(kq, u)), nl);
        } else {
          const float2 qv = make_float2(c.qr[j], c.qi[j]);
          const float2 gv = make_float2(c.gr[j], c.gi[j]);
          un = CAdd(CMul(qk, u), CMul(qv, CMul(gv, ml)));
          vn = CAdd(CAdd(CMul(qk, v), CMul(kq, u)), CMul(gv, CAdd(CMul(qv, nl), ml)));
          const float2 mn = CAdd(CMul(qk, make_float2(a.mr[j], a.mi[j])), ml);
          a.mr[j] = mn.x;
          a.mi[j] = mn.y;
        }
        a.ur[j] = un.x;
        a.ui[j] = un.y;
        a.vr[j] = vn.x;
        a.vi[j] = vn.y;
      }
    }
  }
  if constexpr (!kHGrad) {
#pragma unroll
    for (int j = 0; j < NC; ++j) {
      c.gr[j] *= c.p[j];
      c.gi[j] *= c.p[j];
    }
  }
  // Float sums of kSubSteps steps, then of a tile, then double sums.
  AdjointTotals<float, NC, kHGrad> tile_tot;
  AdjointTotals<double, NC, kHGrad> tot;
  a.ResetSums();
  tile_tot.ResetSums();
  tot.ResetSums();
  // With residual, lane 0 of a channel starts its x_grad sum from y_grad.
  const float rg = residual && ln.g == 0 ? 1.f : 0.f;

  const Bits* x_mat = reinterpret_cast<const Bits*>(x) + ln.b * L * D;
  const Bits* g_mat = reinterpret_cast<const Bits*>(y_grad) + ln.b * L * D;
  Bits* xg_mat = reinterpret_cast<Bits*>(x_grad) + ln.b * L * D;
  const bool* bos_row = bos_mask == nullptr ? nullptr : bos_mask + ln.b * L;

  const int64_t num_tiles = (te - tb + TS - 1) / TS;
  // The first step of the i-th tile walked.
  const auto first = [&](int64_t i) { return tb + (num_tiles - 1 - i) * TS; };
  const auto load = [&](int64_t i) {
    tiles[i % kStages][0].Load(g_mat, D, ln.d0, first(i), te, vec, ln.lane);
    tiles[i % kStages][1].Load(x_mat, D, ln.d0, first(i), te, vec, ln.lane);
  };
#pragma unroll
  for (int i = 0; i < kStages - 2; ++i) {
    if (i < num_tiles) load(i);
    CommitCopies();
  }
  BosBytes<TS> bos_next;
  bos_next.Load(bos_row, first(0), te, ln.lane);
  for (int64_t i = 0; i < num_tiles; ++i) {
    const int64_t t0 = first(i);
    const bool any_bos = bos_next.Any();
    if (any_bos) bos_next.Put(bos[i % 2], ln.lane);
    WaitCopies<kStages - 3>();
    __syncwarp();
    if (i > 0) out[(i - 1) % 2].Store(xg_mat, D, ln.d0, t0 + TS, te, vec, ln.lane);
    if (i + kStages - 2 < num_tiles) load(i + kStages - 2);
    CommitCopies();
    if (i + 1 < num_tiles) bos_next.Load(bos_row, first(i + 1), te, ln.lane);
    const Bits(&gt)[TS][CW] = tiles[i % kStages][0].v;
    const Bits(&xt)[TS][CW] = tiles[i % kStages][1].v;
    Bits(&ot)[TS][CW] = out[i % 2].v;
    if (t0 + TS <= te && !any_bos) {
#pragma unroll 1
      for (int k0 = TS - K; k0 >= 0; k0 -= K) {
        float xg[K];
#pragma unroll
        for (int k = K - 1; k >= 0; --k) {
          const float gv = Elem<T>::ToFloat(gt[k0 + k][ln.c]);
          xg[k] = a.Step(c, Elem<T>::ToFloat(xt[k0 + k][ln.c]), gv, rg * gv);
        }
        tile_tot.Add(a);
        ReduceScatter<G, K>::Run(xg, ln.g);
        PutShare<T, G, K, CW>(ot + k0, xg, ln.g, ln.c);
      }
    } else {
      const int64_t steps = te - t0;
#pragma unroll 1
      for (int k0 = TS - K; k0 >= 0; k0 -= K) {
        MaskChunk<K> bc;
        bc.Read(bos[i % 2] + k0);
        float xg[K];
#pragma unroll
        for (int k = K - 1; k >= 0; --k) {
          xg[k] = 0.f;
          if (k0 + k < steps) {
            const float gv = Elem<T>::ToFloat(gt[k0 + k][ln.c]);
            xg[k] = a.Step(c, Elem<T>::ToFloat(xt[k0 + k][ln.c]), gv, rg * gv);
            if (any_bos && bc[k]) a.Reset();
          }
        }
        tile_tot.Add(a);
        ReduceScatter<G, K>::Run(xg, ln.g);
        PutShare<T, G, K, CW>(ot + k0, xg, ln.g, ln.c);
      }
    }
    tot.Add(tile_tot);
  }
  __syncwarp();
  out[(num_tiles - 1) % 2].Store(xg_mat, D, ln.d0, tb, te, vec, ln.lane);
  if (!ln.active) return;

#pragma unroll
  for (int j = 0; j < NC; ++j) {
    const int64_t n = ln.g * NC + j;
    if (n >= N) continue;
    const int64_t i = ((seg * B + ln.b) * D + ln.d) * N + n;
    const double qr = c.qr[j], qi = c.qi[j];
    const double pv = p[ln.d * N + n];
    const float2 gf = gamma[ln.d * N + n];
    const double gr = gf.x, gi = gf.y;
    // m0 = q mu and n0 = q nu + mu before step 0 (kappa with kHGrad), in segment 0.
    double m0r, m0i, n0r, n0i, mur, mui;
    if constexpr (!kHGrad) {
      m0r = qr * a.ur[j] - qi * a.ui[j];
      m0i = qr * a.ui[j] + qi * a.ur[j];
      n0r = qr * a.vr[j] - qi * a.vi[j] + a.ur[j];
      n0i = qr * a.vi[j] + qi * a.vr[j] + a.ui[j];
      mur = gr * m0r - gi * m0i;
      mui = gr * m0i + gi * m0r;
    } else {
      mur = a.ur[j];
      mui = a.ui[j];
      m0r = qr * a.mr[j] - qi * a.mi[j];
      m0i = qr * a.mi[j] + qi * a.mr[j];
      n0r = a.vr[j];
      n0i = a.vi[j];
    }
    double hr = 0.0, hi = 0.0;
    if (seg == 0) {
      if (h0 != nullptr) {
        const float2 hv = h0[(ln.b * D + ln.d) * N + n];
        hr = hv.x;
        hi = hv.y;
      }
      // dh0 = conj(gamma m0), conj(m0 of kappa) with kHGrad.
      h0_grad[(ln.b * D + ln.d) * N + n] =
          make_float2(static_cast<float>(mur), static_cast<float>(-mui));
    }
    // h0 m0 and h0 n0.
    const double hmr = hr * m0r - hi * m0i, hmi = hr * m0i + hi * m0r;
    const double hnr = hr * n0r - hi * n0i, hni = hr * n0i + hi * n0r;
    if constexpr (!kHGrad) {
      // dp = Re(gamma A), dgamma = conj(p A + h0 m0), dq = conj(gamma (p B + h0 n0)).
      const double Ar = tot.ar[j], Ai = tot.ai[j];
      const double wr = pv * tot.br[j] + hnr, wi = pv * tot.bi[j] + hni;
      p_grad[i] = gr * Ar - gi * Ai;
      gamma_grad[i] = make_double2(pv * Ar + hmr, -(pv * Ai + hmi));
      q_grad[i] = make_double2(gr * wr - gi * wi, -(gr * wi + gi * wr));
    } else {
      // dp = Re(A), dgamma = conj(p E + h0 m0), dq = conj(p B + h0 n0).
      p_grad[i] = tot.ar[j];
      gamma_grad[i] = make_double2(pv * tot.er[j] + hmr, -(pv * tot.ei[j] + hmi));
      q_grad[i] = make_double2(pv * tot.br[j] + hnr, -(pv * tot.bi[j] + hni));
    }
  }
}

// For each segment s but the first: (mu, nu) at its first step from zero after its
// last, and (q^k, k q^(k - 1)) over its k steps, or zeros if a bos cuts it, stored
// at s - 1 of seg_buf [4, S - 1, B, N, D]. y_grad moves in tiles from the last.
template <typename T, int NC, int G, int TS>
__global__ void __launch_bounds__(kNumThreads, 1) CEMASequentialBwdSegmentKernel(
    int64_t B, int64_t D, int64_t N, int64_t L, Segments segs, bool vec,
    const T* __restrict__ y_grad, const float2* __restrict__ q,
    const bool* __restrict__ bos_mask, float2* __restrict__ seg_buf) {
  using Bits = typename Elem<T>::Bits;
  constexpr int CW = 32 / G;
  extern __shared__ uint4 smem[];
  const Lane<G> ln(D);
  if (ln.d0 >= D) return;
  auto& tiles = reinterpret_cast<SegSmem<T, G, TS>*>(smem)->tiles[threadIdx.x / 32];
  auto& bos = reinterpret_cast<SegSmem<T, G, TS>*>(smem)->bos[threadIdx.x / 32];
  const int64_t seg = blockIdx.y + 1;
  const int64_t tb = seg * segs.steps;
  const int64_t te = tb + segs.steps < L ? tb + segs.steps : L;

  float qr[NC], qi[NC], ur[NC], ui[NC], vr[NC], vi[NC];
  LoadStates(q + ln.d * N, 1, N, ln.g, qr, qi);
  ResetStates(ur, ui);
  ResetStates(vr, vi);
  const auto step = [&](float gv) {
#pragma unroll
    for (int j = 0; j < NC; ++j) {
      const float nr = fmaf(qr[j], vr[j], fmaf(-qi[j], vi[j], ur[j]));
      vi[j] = fmaf(qr[j], vi[j], fmaf(qi[j], vr[j], ui[j]));
      vr[j] = nr;
      const float m_r = fmaf(qr[j], ur[j], fmaf(-qi[j], ui[j], gv));
      ui[j] = fmaf(qr[j], ui[j], qi[j] * ur[j]);
      ur[j] = m_r;
    }
  };
  const Bits* g_mat = reinterpret_cast<const Bits*>(y_grad) + ln.b * L * D;
  const bool* bos_row = bos_mask == nullptr ? nullptr : bos_mask + ln.b * L;

  const int64_t num_tiles = (te - tb + TS - 1) / TS;
  const auto first = [&](int64_t i) { return tb + (num_tiles - 1 - i) * TS; };
#pragma unroll
  for (int i = 0; i < kStages - 2; ++i) {
    if (i < num_tiles) tiles[i].Load(g_mat, D, ln.d0, first(i), te, vec, ln.lane);
    CommitCopies();
  }
  bool reset = false;
  BosBytes<TS> bos_next;
  bos_next.Load(bos_row, first(0), te, ln.lane);
  for (int64_t i = 0; i < num_tiles; ++i) {
    const int64_t t0 = first(i);
    const bool any_bos = bos_next.Any();
    if (any_bos) bos_next.Put(bos[i % 2], ln.lane);
    WaitCopies<kStages - 3>();
    __syncwarp();
    if (i + kStages - 2 < num_tiles) {
      tiles[(i + kStages - 2) % kStages].Load(g_mat, D, ln.d0, first(i + kStages - 2), te, vec,
                                              ln.lane);
    }
    CommitCopies();
    if (i + 1 < num_tiles) bos_next.Load(bos_row, first(i + 1), te, ln.lane);
    const Bits(&gt)[TS][CW] = tiles[i % kStages].v;
    if (t0 + TS <= te && !any_bos) {
#pragma unroll
      for (int k = TS - 1; k >= 0; --k) step(Elem<T>::ToFloat(gt[k][ln.c]));
    } else {
      reset = reset || any_bos;
      MaskChunk<TS> bc;
      bc.Read(bos[i % 2]);
      const int64_t steps = te - t0;
#pragma unroll
      for (int k = TS - 1; k >= 0; --k) {
        if (k < steps) {
          step(Elem<T>::ToFloat(gt[k][ln.c]));
          if (any_bos && bc[k]) {
            ResetStates(ur, ui);
            ResetStates(vr, vi);
          }
        }
      }
    }
  }
  if (!ln.active) return;
  const int64_t stride = (segs.count - 1) * B * N * D;
  float2* buf = seg_buf + ((seg - 1) * B + ln.b) * N * D + ln.d;
  StoreStates(buf, D, N, ln.g, ur, ui);
  StoreStates(buf + stride, D, N, ln.g, vr, vi);
#pragma unroll
  for (int j = 0; j < NC; ++j) {
    const int64_t n = ln.g * NC + j;
    if (n >= N) continue;
    float2 qk = make_float2(0.f, 0.f), kq = make_float2(0.f, 0.f);
    if (!reset) PowPair(qr[j], qi[j], te - tb, qk, kq);
    buf[2 * stride + n * D] = qk;
    buf[3 * stride + n * D] = kq;
  }
}

// Groups per (b, d) for NC states per group: a power of 2 covering N.
int GroupsPerRow(int64_t N, int NC) {
  int G = 1;
  while (G * NC < N) G *= 2;
  return G;
}

c10::MaybeOwned<torch::Tensor> ContiguousOrUndefined(const c10::optional<torch::Tensor>& t) {
  return t.has_value() ? t->expect_contiguous()
                       : c10::MaybeOwned<torch::Tensor>::owned(std::in_place);
}

bool IsAligned(const void* ptr, int64_t bytes) {
  return reinterpret_cast<uintptr_t>(ptr) % bytes == 0;
}

template <int V>
using Int = std::integral_constant<int, V>;

// Calls f(Int<G>()) for G a power of 2 in [kMinG, kMaxG].
template <int kMinG, int kMaxG, typename F>
void DispatchGroups(int G, const F& f) {
  if constexpr (kMinG <= kMaxG) {
    if (G == kMinG) return f(Int<kMinG>());
    DispatchGroups<kMinG * 2, kMaxG>(G, f);
  } else {
    TORCH_CHECK(false, "unsupported groups per row ", G);
  }
}

unsigned NumBlocks(int64_t B, int64_t D, int G) {
  const int64_t ch = kNumThreads / G;
  return static_cast<unsigned>(B * ((D + ch - 1) / ch));
}

// The share of the last wave of blocks over the SMs that is busy.
double WaveFill(int64_t blocks) {
  const int64_t sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  return static_cast<double>(blocks) / ((blocks + sms - 1) / sms * sms);
}

// One segment if the rows give at least split_below lanes or L is too short, else
// segments for about target lanes, more (up to twice) while the blocks leave the
// last wave underfilled.
Segments Split(int64_t L, int64_t B, int64_t D, int G, int64_t split_below, int64_t target) {
  const int64_t row_lanes = B * D * G;
  const int64_t lanes = (row_lanes + 31) / 32 * 32;
  if (row_lanes >= split_below) return {1, L};
  const auto segments = [&](int64_t want) {
    want = want < kMaxSegments ? want : kMaxSegments;
    int64_t steps = (L + want - 1) / want;
    steps = steps < kSplitMinSteps ? kSplitMinSteps : steps;
    steps = (steps + kSegmentAlign - 1) / kSegmentAlign * kSegmentAlign;
    return Segments{(L + steps - 1) / steps, steps};
  };
  const int64_t want = (target + lanes - 1) / lanes;
  Segments segs = segments(want);
  const int64_t blocks = NumBlocks(B, D, G);
  for (int64_t w = want + 1; w <= 2 * want && WaveFill(blocks * segs.count) < 0.8; ++w) {
    const Segments more = segments(w);
    if (more.count > segs.count) segs = more;
  }
  return segs;
}

template <typename T, int NC, int G, int TS, bool kSplit>
void LaunchFwd(int64_t B, int64_t D, int64_t N, int64_t L, const Segments& segs, bool vec,
               bool residual, const torch::Tensor& x, const torch::Tensor& p,
               const torch::Tensor& q, const torch::Tensor& gamma, const bool* bos_mask,
               const float2* h0, torch::Tensor& y, torch::Tensor& h, cudaStream_t stream) {
  const unsigned blocks = NumBlocks(B, D, G);
  constexpr int kSmem = sizeof(FwdSmem<T, G, TS>);
  const float* p_data = p.const_data_ptr<float>();
  const float2* q_data = reinterpret_cast<const float2*>(q.const_data_ptr());
  const float2* gamma_data = reinterpret_cast<const float2*>(gamma.const_data_ptr());
  // (decay, state) of each segment but the last, [S - 1, B, N, D].
  torch::Tensor seg_buf;
  float2* seg_decay = nullptr;
  float2* seg_state = nullptr;
  if constexpr (kSplit) {
    seg_buf = torch::empty({2, segs.count - 1, B, N, D}, h.options());
    seg_decay = reinterpret_cast<float2*>(seg_buf.mutable_data_ptr());
    seg_state = seg_decay + (segs.count - 1) * B * N * D;
    constexpr int kSegSmem = sizeof(SegSmem<T, G, TS>);
    const auto kernel = CEMASequentialFwdSegmentKernel<T, NC, G, TS>;
    C10_CUDA_CHECK(
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSegSmem));
    kernel<<<dim3(blocks, static_cast<unsigned>(segs.count - 1)), kNumThreads, kSegSmem, stream>>>(
        B, D, N, L, segs, vec, x.const_data_ptr<T>(), p_data, q_data, gamma_data,
        bos_mask, seg_decay, seg_state);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  const auto kernel = CEMASequentialFwdKernel<T, NC, G, TS, kSplit>;
  C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
  kernel<<<dim3(blocks, static_cast<unsigned>(segs.count)), kNumThreads, kSmem, stream>>>(
      B, D, N, L, segs, vec, residual, x.const_data_ptr<T>(), p_data, q_data, gamma_data,
      bos_mask, h0, seg_decay, seg_state, y.mutable_data_ptr<T>(),
      reinterpret_cast<float2*>(h.mutable_data_ptr()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename T, int NC, int G, int TS, bool kSplit, bool kHGrad>
void LaunchBwd(int64_t B, int64_t D, int64_t N, int64_t L, const Segments& segs, bool vec,
               bool residual, const torch::Tensor& y_grad, const float2* h_grad,
               const torch::Tensor& x, const torch::Tensor& p, const torch::Tensor& q,
               const torch::Tensor& gamma, const bool* bos_mask, const float2* h0,
               torch::Tensor& x_grad, torch::Tensor& p_grad, torch::Tensor& q_grad,
               torch::Tensor& gamma_grad, torch::Tensor& h0_grad, cudaStream_t stream) {
  const unsigned blocks = NumBlocks(B, D, G);
  const float2* q_data = reinterpret_cast<const float2*>(q.const_data_ptr());
  torch::Tensor seg_buf;
  const float2* seg_data = nullptr;
  if constexpr (kSplit) {
    seg_buf = torch::empty({4, segs.count - 1, B, N, D}, h0_grad.options());
    constexpr int kSmem = sizeof(SegSmem<T, G, TS>);
    const auto kernel = CEMASequentialBwdSegmentKernel<T, NC, G, TS>;
    C10_CUDA_CHECK(
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
    kernel<<<dim3(blocks, static_cast<unsigned>(segs.count - 1)), kNumThreads, kSmem, stream>>>(
        B, D, N, L, segs, vec, y_grad.const_data_ptr<T>(), q_data, bos_mask,
        reinterpret_cast<float2*>(seg_buf.mutable_data_ptr()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    seg_data = reinterpret_cast<const float2*>(seg_buf.const_data_ptr());
  }
  constexpr int kSmem = sizeof(BwdSmem<T, G, TS>);
  const auto kernel = CEMASequentialBwdKernel<T, NC, G, TS, kSplit, kHGrad>;
  C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
  kernel<<<dim3(blocks, static_cast<unsigned>(segs.count)), kNumThreads, kSmem, stream>>>(
      B, D, N, L, segs, vec, residual, y_grad.const_data_ptr<T>(), h_grad,
      x.const_data_ptr<T>(), p.const_data_ptr<float>(), q_data,
      reinterpret_cast<const float2*>(gamma.const_data_ptr()), bos_mask, h0, seg_data,
      x_grad.mutable_data_ptr<T>(), p_grad.mutable_data_ptr<double>(),
      reinterpret_cast<double2*>(q_grad.mutable_data_ptr()),
      reinterpret_cast<double2*>(gamma_grad.mutable_data_ptr()),
      reinterpret_cast<float2*>(h0_grad.mutable_data_ptr()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

#define CEMA_SEQUENTIAL_DISPATCH_TYPES(TYPE, NAME, ...)              \
  AT_DISPATCH_SWITCH(TYPE, NAME,                                     \
                     AT_DISPATCH_CASE(at::kFloat, __VA_ARGS__)       \
                     AT_DISPATCH_CASE(at::kHalf, __VA_ARGS__)        \
                     AT_DISPATCH_CASE(at::kBFloat16, __VA_ARGS__))

void CheckInputs(const torch::Tensor& x, const torch::Tensor& p, const torch::Tensor& q,
                 const torch::Tensor& gamma, const c10::optional<torch::Tensor>& bos_mask) {
  TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
  TORCH_CHECK(x.dim() == 3, "x must have shape [B, L, D]");
  TORCH_CHECK(x.scalar_type() == at::kFloat || x.scalar_type() == at::kHalf ||
                  x.scalar_type() == at::kBFloat16,
              "x must be float32, float16 or bfloat16, but got ", x.scalar_type());
  const int64_t B = x.size(0);
  const int64_t L = x.size(1);
  const int64_t D = x.size(2);
  TORCH_CHECK(B > 0 && D > 0 && L > 0, "x must be non-empty, but got shape ", x.sizes());
  TORCH_CHECK(p.dim() == 2 && p.size(0) == D, "p must have shape [D, N]");
  const int64_t N = p.size(1);
  TORCH_CHECK(N >= 1 && N <= kMaxN, "N must be in [1, ", kMaxN, "], but got N=", N);
  TORCH_CHECK(p.scalar_type() == at::kFloat, "p must be float32");
  TORCH_CHECK(q.sizes() == p.sizes() && q.scalar_type() == at::kComplexFloat,
              "q must be complex64 with shape [D, N]");
  TORCH_CHECK(gamma.sizes() == p.sizes() && gamma.scalar_type() == at::kComplexFloat,
              "gamma must be complex64 with shape [D, N]");
  if (bos_mask.has_value()) {
    TORCH_CHECK(bos_mask->scalar_type() == at::kBool && bos_mask->dim() == 2 &&
                    bos_mask->size(0) == B && bos_mask->size(1) == L,
                "bos_mask must be bool with shape [B, L]");
  }
}

void CheckStates(const c10::optional<torch::Tensor>& h, int64_t B, int64_t D, int64_t N,
                 const char* name) {
  if (h.has_value()) {
    TORCH_CHECK(h->scalar_type() == at::kComplexFloat && h->dim() == 3 && h->size(0) == B &&
                    h->size(1) == D && h->size(2) == N,
                name, " must be complex64 with shape [B, D, N]");
  }
}

// 16-byte chunks of rows of D elements, all 16-byte aligned.
bool VecRows(int64_t D, int64_t element_size, std::initializer_list<const void*> ptrs) {
  if (D * element_size % 16 != 0) return false;
  for (const void* ptr : ptrs) {
    if (!IsAligned(ptr, 16)) return false;
  }
  return true;
}

template <bool V>
using Bool = std::bool_constant<V>;

// Sums the gradient partials [parts, D * N] of p, q and gamma in double in a fixed
// order, as float.
__global__ void __launch_bounds__(kNumThreads) SumGradsKernel(
    int64_t parts, int64_t DN, const double* __restrict__ p_part,
    const double2* __restrict__ q_part, const double2* __restrict__ gamma_part,
    float* __restrict__ p_grad, float2* __restrict__ q_grad, float2* __restrict__ gamma_grad) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * kNumThreads + threadIdx.x;
  if (i >= DN) return;
  double p = 0.0, qr = 0.0, qi = 0.0, gr = 0.0, gi = 0.0;
  for (int64_t k = 0; k < parts; ++k) {
    p += p_part[k * DN + i];
    const double2 qv = q_part[k * DN + i];
    const double2 gv = gamma_part[k * DN + i];
    qr += qv.x;
    qi += qv.y;
    gr += gv.x;
    gi += gv.y;
  }
  p_grad[i] = static_cast<float>(p);
  q_grad[i] = make_float2(static_cast<float>(qr), static_cast<float>(qi));
  gamma_grad[i] = make_float2(static_cast<float>(gr), static_cast<float>(gi));
}

// SumGradsKernel into new tensors.
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> SumGrads(const torch::Tensor& p_part,
                                                                 const torch::Tensor& q_part,
                                                                 const torch::Tensor& gamma_part,
                                                                 int64_t D, int64_t N,
                                                                 cudaStream_t stream) {
  const int64_t DN = D * N;
  const int64_t parts = p_part.numel() / DN;
  torch::Tensor p_grad = torch::empty({D, N}, p_part.options().dtype(at::kFloat));
  torch::Tensor q_grad = torch::empty({D, N}, q_part.options().dtype(at::kComplexFloat));
  torch::Tensor gamma_grad = torch::empty_like(q_grad);
  SumGradsKernel<<<static_cast<unsigned>((DN + kNumThreads - 1) / kNumThreads), kNumThreads, 0,
                   stream>>>(
      parts, DN, p_part.const_data_ptr<double>(),
      reinterpret_cast<const double2*>(q_part.const_data_ptr()),
      reinterpret_cast<const double2*>(gamma_part.const_data_ptr()),
      p_grad.mutable_data_ptr<float>(), reinterpret_cast<float2*>(q_grad.mutable_data_ptr()),
      reinterpret_cast<float2*>(gamma_grad.mutable_data_ptr()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return std::make_tuple(std::move(p_grad), std::move(q_grad), std::move(gamma_grad));
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor> CEMASequentialScanCUDAFwd(
    const torch::Tensor& x, const torch::Tensor& p, const torch::Tensor& q,
    const torch::Tensor& gamma, const c10::optional<torch::Tensor>& bos_mask,
    const c10::optional<torch::Tensor>& h0, bool residual) {
  CheckInputs(x, p, q, gamma, bos_mask);
  const int64_t B = x.size(0);
  const int64_t L = x.size(1);
  const int64_t D = x.size(2);
  const int64_t N = p.size(1);
  CheckStates(h0, B, D, N, "h0");

  c10::MaybeOwned<torch::Tensor> x_c = x.expect_contiguous();
  c10::MaybeOwned<torch::Tensor> p_c = p.expect_contiguous();
  c10::MaybeOwned<torch::Tensor> q_c = q.expect_contiguous();
  c10::MaybeOwned<torch::Tensor> gamma_c = gamma.expect_contiguous();
  c10::MaybeOwned<torch::Tensor> bos_c = ContiguousOrUndefined(bos_mask);
  c10::MaybeOwned<torch::Tensor> h0_c = ContiguousOrUndefined(h0);

  torch::Tensor y = torch::empty_like(*x_c, at::MemoryFormat::Contiguous);
  torch::Tensor h =
      torch::empty({B, D, N}, q.options().memory_format(at::MemoryFormat::Contiguous));

  const bool* bos_data = bos_c->defined() ? bos_c->const_data_ptr<bool>() : nullptr;
  const float2* h0_data =
      h0_c->defined() ? reinterpret_cast<const float2*>(h0_c->const_data_ptr()) : nullptr;
  const bool vec = VecRows(D, x.element_size(), {x_c->const_data_ptr(), y.const_data_ptr()});

  at::cuda::OptionalCUDAGuard guard(at::device_of(x));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  CEMA_SEQUENTIAL_DISPATCH_TYPES(x.scalar_type(), "CEMASequentialScanCUDAFwd", [&]() {
    // States per group, and when and how far to split L.
    constexpr bool kFloat = std::is_same_v<scalar_t, float>;
    int nc = N <= 2 ? 1 : N <= 4 ? 2 : kFloat && N <= 8 && B * D < 16384 ? 2 : 4;
    const int64_t split_below = N == 2 || (kFloat && N <= 8) ? 32768 : 16384;
    const int64_t target = N == 1 || N == 8 ? 32768 : 65536;
    Segments segs = Split(L, B, D, GroupsPerRow(N, nc), split_below, target);
    // Unsplit, 2 states per group if 4 leave the last wave of blocks underfilled.
    if (nc == 4 && segs.count == 1) {
      const double fill4 = WaveFill(NumBlocks(B, D, GroupsPerRow(N, 4)));
      if (fill4 < 0.8 && WaveFill(NumBlocks(B, D, GroupsPerRow(N, 2))) > fill4) nc = 2;
    }
    const auto launch = [&](auto states, auto groups) {
      constexpr int kNC = decltype(states)::value;
      constexpr int kG = decltype(groups)::value;
      // Tiles of 128 bytes of steps per channel, 64 with 4 states per group.
      constexpr int kTS = (kNC == 4 ? 64 : 128) / sizeof(scalar_t);
      if (segs.count > 1) {
        LaunchFwd<scalar_t, kNC, kG, kTS, true>(B, D, N, L, segs, vec, residual, *x_c, *p_c,
                                                *q_c, *gamma_c, bos_data, h0_data, y, h, stream);
      } else {
        LaunchFwd<scalar_t, kNC, kG, kTS, false>(B, D, N, L, segs, vec, residual, *x_c, *p_c,
                                                 *q_c, *gamma_c, bos_data, h0_data, y, h, stream);
      }
    };
    const int G = GroupsPerRow(N, nc);
    if (nc == 1) {
      DispatchGroups<1, 2>(G, [&](auto groups) { launch(Int<1>(), groups); });
    } else if (nc == 2) {
      DispatchGroups<2, 16>(G, [&](auto groups) { launch(Int<2>(), groups); });
    } else {
      DispatchGroups<2, 8>(G, [&](auto groups) { launch(Int<4>(), groups); });
    }
  });
  return std::make_tuple(std::move(y), std::move(h));
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
           torch::Tensor>
CEMASequentialScanCUDABwd(const torch::Tensor& y_grad,
                          const c10::optional<torch::Tensor>& h_grad,
                          const torch::Tensor& x, const torch::Tensor& p,
                          const torch::Tensor& q, const torch::Tensor& gamma,
                          const c10::optional<torch::Tensor>& bos_mask,
                          const c10::optional<torch::Tensor>& h0, bool residual) {
  CheckInputs(x, p, q, gamma, bos_mask);
  const int64_t B = x.size(0);
  const int64_t L = x.size(1);
  const int64_t D = x.size(2);
  const int64_t N = p.size(1);
  CheckStates(h_grad, B, D, N, "h_grad");
  CheckStates(h0, B, D, N, "h0");
  TORCH_CHECK(y_grad.sizes() == x.sizes() && y_grad.scalar_type() == x.scalar_type(),
              "y_grad must match x");

  c10::MaybeOwned<torch::Tensor> yg_c = y_grad.expect_contiguous();
  c10::MaybeOwned<torch::Tensor> x_c = x.expect_contiguous();
  c10::MaybeOwned<torch::Tensor> p_c = p.expect_contiguous();
  c10::MaybeOwned<torch::Tensor> q_c = q.expect_contiguous();
  c10::MaybeOwned<torch::Tensor> gamma_c = gamma.expect_contiguous();
  c10::MaybeOwned<torch::Tensor> bos_c = ContiguousOrUndefined(bos_mask);
  c10::MaybeOwned<torch::Tensor> hg_c = ContiguousOrUndefined(h_grad);
  c10::MaybeOwned<torch::Tensor> h0_c = ContiguousOrUndefined(h0);

  // States per group, and when and how far to split L. For N > 4, 2 states per
  // group if 4 would split L or leave the last wave of blocks underfilled where 2
  // would not.
  const int64_t target = N <= 4 ? 32768 : 65536;
  int nc = N <= 2 ? 1 : N <= 4 ? 2 : 4;
  Segments segs = Split(L, B, D, GroupsPerRow(N, nc), 16384, target);
  if (nc == 4) {
    const Segments segs2 = Split(L, B, D, GroupsPerRow(N, 2), 16384, target);
    const double fill4 = WaveFill(NumBlocks(B, D, GroupsPerRow(N, 4)));
    if ((N <= 8 && segs.count > 1 && segs2.count == 1) ||
        (segs.count == 1 && fill4 < 0.8 && WaveFill(NumBlocks(B, D, GroupsPerRow(N, 2))) > fill4)) {
      nc = 2;
      segs = segs2;
    }
  }
  const int G = GroupsPerRow(N, nc);
  torch::Tensor x_grad = torch::empty_like(*x_c, at::MemoryFormat::Contiguous);
  torch::Tensor p_grad = torch::empty({segs.count, B, D, N}, p.options().dtype(at::kDouble));
  torch::Tensor q_grad =
      torch::empty({segs.count, B, D, N}, q.options().dtype(at::kComplexDouble));
  torch::Tensor gamma_grad = torch::empty_like(q_grad);
  torch::Tensor h0_grad = torch::empty({B, D, N}, q.options());

  const bool* bos_data = bos_c->defined() ? bos_c->const_data_ptr<bool>() : nullptr;
  const float2* hg_data =
      hg_c->defined() ? reinterpret_cast<const float2*>(hg_c->const_data_ptr()) : nullptr;
  const float2* h0_data =
      h0_c->defined() ? reinterpret_cast<const float2*>(h0_c->const_data_ptr()) : nullptr;
  const bool vec = VecRows(D, x.element_size(),
                           {x_c->const_data_ptr(), yg_c->const_data_ptr(),
                            x_grad.const_data_ptr()});

  at::cuda::OptionalCUDAGuard guard(at::device_of(x));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  CEMA_SEQUENTIAL_DISPATCH_TYPES(x.scalar_type(), "CEMASequentialScanCUDABwd", [&]() {
    // Tiles of 128 bytes of steps per channel.
    constexpr int kTS = 128 / sizeof(scalar_t);
    const auto launch = [&](auto states, auto groups) {
      constexpr int kNC = decltype(states)::value;
      constexpr int kG = decltype(groups)::value;
      const auto run = [&](auto split, auto has_h_grad) {
        LaunchBwd<scalar_t, kNC, kG, kTS, decltype(split)::value, decltype(has_h_grad)::value>(
            B, D, N, L, segs, vec, residual, *yg_c, hg_data, *x_c, *p_c, *q_c, *gamma_c,
            bos_data, h0_data, x_grad, p_grad, q_grad, gamma_grad, h0_grad, stream);
      };
      if (segs.count > 1) {
        hg_data != nullptr ? run(Bool<true>(), Bool<true>()) : run(Bool<true>(), Bool<false>());
      } else {
        hg_data != nullptr ? run(Bool<false>(), Bool<true>()) : run(Bool<false>(), Bool<false>());
      }
    };
    if (nc == 1) {
      DispatchGroups<1, 2>(G, [&](auto groups) { launch(Int<1>(), groups); });
    } else if (nc == 2) {
      DispatchGroups<2, 16>(G, [&](auto groups) { launch(Int<2>(), groups); });
    } else {
      DispatchGroups<2, 8>(G, [&](auto groups) { launch(Int<4>(), groups); });
    }
  });
  // Partials per (segment, b, d, n), summed over segments and b.
  auto [p_sum, q_sum, gamma_sum] = SumGrads(p_grad, q_grad, gamma_grad, D, N, stream);
  return std::make_tuple(std::move(x_grad), std::move(p_sum), std::move(q_sum),
                         std::move(gamma_sum), std::move(h0_grad));
}

#undef CEMA_SEQUENTIAL_DISPATCH_TYPES

}  // namespace ops
}  // namespace xllm
