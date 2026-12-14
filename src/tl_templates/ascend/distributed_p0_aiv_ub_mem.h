#pragma once

#include "tl_templates/ascend/distributed_gemm.h"

// Private Pull-only AOT ABI for the HCCL AIV UB_MEM backend. This is
// intentionally not interchangeable with the AIN team/window ABI.
namespace tl {
namespace dist_p0 {

#ifdef TL_DIST_P0_UB_MEM_MESH
using ::tl::dist_p0_mesh::kMaxParams;
using ::tl::dist_p0_mesh::kMaxRanks;
using ::tl::dist_p0_mesh::Launch;
#else
constexpr uint32_t kMaxParams = 16;

struct Window {
  uint64_t local;
  uint64_t remote;
  uint64_t bytes;
};

struct Launch {
  int32_t rank;
  int32_t world;
  Window windows[kMaxParams];
};
static_assert(sizeof(Window) == 24 && sizeof(Launch) == 392);
#endif

struct Region {
  uint32_t index;
  uint32_t width;
  uint64_t offset;
  uint64_t count;
};

struct Remote {
  Region region;
  int32_t peer;
};

struct Work {
  uint64_t sequence;
};

// One active AIV issuer per block. UB [0, 128 KiB) and EVENT_ID0 are
// local to that AIV and reserved by the exporter. One in-flight work.
class Context {
public:
#ifdef TL_DIST_P0_UB_MEM_MESH
  __aicore__ Context(__gm__ const Launch *launch, int32_t expected_world) : launch_(launch) {
    Require(WorldSize() == expected_world && Rank() >= 0 && Rank() < WorldSize());
  }
#else
  __aicore__ explicit Context(__gm__ const Launch *launch) : launch_(launch) {}
#endif
  __aicore__ int32_t Rank() const { return launch_->rank; }
  __aicore__ int32_t WorldSize() const { return launch_->world; }

  __aicore__ Work Get(Remote src, Region dst) {
    if ASC_IS_AIV {
      Require(!pending_ && sequence_ != UINT64_MAX);
#ifdef TL_DIST_P0_UB_MEM_MESH
      Require(src.peer >= 0 && src.peer < WorldSize() && src.peer != Rank());
#else
      Require(WorldSize() == 2 && (Rank() == 0 || Rank() == 1) &&
              src.peer == 1 - Rank());
#endif
      Require(src.region.width == 4 && dst.width == 4 && src.region.count == dst.count);
      const auto src_addr = CheckRegion(src.region, src.peer);
      const auto dst_addr = CheckRegion(dst, -1);
      bytes_ = dst.count * dst.width;
      // P0 starts with 32-byte-aligned offsets and byte lengths; the ABI
      // rejects unsupported alignment instead of rounding into adjacent data.
      Require(bytes_ <= kScratchBytes && (bytes_ & 31) == 0 &&
              ((src.region.offset * 4) & 31) == 0 && ((dst.offset * 4) & 31) == 0);
      pending_ = true;
      if (bytes_ != 0) {
        asc_copy_gm2ub_align(Scratch(),
                            reinterpret_cast<__gm__ int8_t *>(src_addr),
                            static_cast<uint32_t>(bytes_));
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        // Queue the local store without draining it on the Scalar pipe.
        asc_copy_ub2gm_align(reinterpret_cast<__gm__ int8_t *>(dst_addr), Scratch(),
                            static_cast<uint32_t>(bytes_));
        set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
      }
    }
    return {++sequence_};
  }

  __aicore__ void Wait(Work work) {
    if ASC_IS_AIV {
      Require(work.sequence > 0 && work.sequence <= sequence_);
      if (!pending_ || work.sequence != sequence_)
        return;
      if (bytes_ != 0)
        wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
      pending_ = false;
    }
  }

  __aicore__ void Finish() const { Require(!pending_); }

private:
  static constexpr uint64_t kScratchBytes = 128ULL << 10;

  __aicore__ static void Require(bool valid) {
    if (!valid)
      trap();
  }

  __aicore__ uint64_t CheckRegion(Region r, int32_t peer) const {
    Require(r.index < kMaxParams && r.width == 4);
    auto &window = launch_->windows[r.index];
#ifdef TL_DIST_P0_UB_MEM_MESH
    const uint64_t address = peer >= 0 ? window.peer[peer] : window.local;
#else
    const uint64_t address = peer >= 0 ? window.remote : window.local;
#endif
    const uint64_t capacity = window.bytes / r.width;
    Require(address != 0 && (address & 31) == 0 && r.offset <= capacity &&
            r.count <= capacity - r.offset && window.bytes <= UINT64_MAX - address);
    return address + r.offset * r.width;
  }

  __aicore__ static __ubuf__ int8_t *Scratch() {
    return reinterpret_cast<__ubuf__ int8_t *>(0);
  }

  __gm__ const Launch *launch_;
  uint64_t sequence_ = 0;
  uint64_t bytes_ = 0;
  bool pending_ = false;
};

}  // namespace dist_p0
}  // namespace tl
