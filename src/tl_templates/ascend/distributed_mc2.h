#pragma once

#include <adv_api/hccl/hccl.h>
#include <kernel_operator.h>
#include "mc2_all_gather_abi.h"

namespace tl::dist_p0 {

struct Region {
  uint32_t index;
  uint32_t width;
  uint64_t offset;
  uint64_t count;
};

struct GatherLayout {
  uint32_t ranks;
  uint64_t count;
  uint64_t stride;
  uint64_t repeat;
};

class Context {
public:
  __aicore__ explicit Context(__gm__ const Launch* launch) : launch_(launch) {
    Init(launch->context, launch->init_tiling);
  }

  template <bool commit = false>
  __aicore__ int32_t AllGather(Region x, Region y, AscendC::HcclDataType dtype, GatherLayout layout) {
    Require(issued_ < kMaxRequests);
    CheckLayout(x.count, y.count, layout);
    if constexpr (commit)
      AscendC::PipeBarrier<PIPE_ALL>();
    const auto repeat = static_cast<uint8_t>(layout.repeat);
    auto work = hccl_.template AllGather<commit>(Address(x), Address(y), layout.count, dtype, layout.stride, repeat);
    Require(work >= 0);
    requests_[issued_] = {work, repeat, static_cast<uint8_t>(commit ? repeat : 0), 0};
    return issued_++;
  }

  __aicore__ void Commit(int32_t id) {
    Require(id >= 0 && id < issued_);
    auto& request = requests_[id];
    Require(request.committed < request.repeat);
    AscendC::PipeBarrier<PIPE_ALL>();
    hccl_.Commit(request.handle);
    ++request.committed;
  }

  __aicore__ void Wait(int32_t id) {
    Require(id == next_wait_ && id < issued_);
    auto& request = requests_[id];
    Require(request.waited < request.committed);
    Require(hccl_.Wait(request.handle) == 0);
    if (++request.waited == request.repeat)
      ++next_wait_;
    AscendC::PipeBarrier<PIPE_ALL>();
  }

  __aicore__ void Finish() {
    // Finalizing an uncommitted request can hang the server.
    Require(next_wait_ == issued_);
    hccl_.Finalize();
    AscendC::PipeBarrier<PIPE_ALL>();
  }

private:
  __aicore__ static void Require(bool ok) {
    if (!ok)
      trap();
  }

  __aicore__ void Init(uint64_t context, uint64_t tiling) {
    Require(g_coreType == AscendC::AIV && AscendC::GetBlockIdx() == 0);
    Require(context != 0 && tiling != 0 && tiling % sizeof(uint64_t) == 0);
    AscendC::InitSocState();
    AscendC::PipeBarrier<PIPE_ALL>();
    auto* gm = reinterpret_cast<__gm__ const uint32_t*>(tiling);
    auto* local = reinterpret_cast<uint32_t*>(&tiling_);
    for (size_t i = 0; i < sizeof(tiling_) / sizeof(uint32_t); ++i)
      local[i] = gm[i];
    hccl_.InitV2(reinterpret_cast<GM_ADDR>(context), &tiling_);
    if (hccl_.SetCcTilingV2(offsetof(tl::mc2::Tiling, all_gather)) != 0) {
      hccl_.Finalize();
      trap();
    }
  }

  __aicore__ void CheckLayout(uint64_t input, uint64_t output, GatherLayout& layout) {
    // Check runtime scalars before narrowing repeat or multiplying counts.
    Require(layout.ranks >= 2 && hccl_.GetRankDim() == layout.ranks);
    Require(layout.repeat > 0 && layout.repeat <= 255);
    Require(layout.count > 0 && layout.count <= input / layout.repeat);
    const uint64_t total = layout.count * layout.repeat;
    if (layout.stride == 0 && layout.repeat > 1)
      layout.stride = total;
    const uint64_t pitch = layout.stride ? layout.stride : total;
    Require(pitch >= total && output >= total && pitch <= (output - total) / (layout.ranks - 1));
  }

  __aicore__ GM_ADDR Address(Region region) const {
    Require(region.index < 16 && region.width == 4);
    const uint64_t base = launch_->gm[region.index];
    Require(base != 0);
    return reinterpret_cast<GM_ADDR>(base + region.offset * region.width);
  }

  struct Request {
    AscendC::HcclHandle handle;
    uint8_t repeat;
    uint8_t committed;
    uint8_t waited;
  };
  static constexpr int32_t kMaxRequests = 63;
  Request requests_[kMaxRequests];
  int32_t issued_ = 0;
  int32_t next_wait_ = 0;
  tl::mc2::Tiling tiling_;
  static constexpr AscendC::HcclServerConfig kAiv0 = {AscendC::CoreType::ON_AIV, 0};
#if defined(TL_MC2_CCU)
  AscendC::Hccl<AscendC::HCCL_SERVER_TYPE_CCU, kAiv0> hccl_;
#else
  AscendC::Hccl<AscendC::HCCL_SERVER_TYPE_AICPU, kAiv0> hccl_;
#endif
  __gm__ const Launch* launch_;
};

} // namespace tl::dist_p0
