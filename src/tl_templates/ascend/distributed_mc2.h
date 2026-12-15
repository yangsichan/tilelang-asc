#pragma once

#include <adv_api/hccl/hccl.h>
#include <adv_api/kernel_tiling.h>
#include "dcache_bypass.h"

namespace tl::dist_p0 {

// Borrowed from the framework for the duration of the launch. The tiling
// record is one Mc2InitTiling followed by a Mc2CcTiling for each prepare.
struct Launch {
  uint64_t context;
  uint64_t init_tiling;
  uint64_t gm[16];
};

struct Region {
  uint32_t index;
  uint32_t width;
  uint64_t offset;
  uint64_t count;
};

class Context {
public:
  __aicore__ explicit Context(__gm__ const Launch* launch) : launch_(launch) {
    Require(launch_->context != 0 && launch_->init_tiling != 0);
    // InitV2 consumes scalar-local tiling, unlike the legacy Init API.
    auto gm = reinterpret_cast<__gm__ const uint64_t*>(launch_->init_tiling);
    Require(launch_->init_tiling % sizeof(uint64_t) == 0);
    for (size_t i = 0; i < kTilingWords; ++i)
      tiling_[i] = gm[i];
    hccl_.InitV2(reinterpret_cast<GM_ADDR>(launch_->context), tiling_);
    Require(hccl_.GetRankDim() == TL_MC2_WORLD);
  }

  __aicore__ int Rank() { return hccl_.GetRankId(); }
  __aicore__ int WorldSize() { return TL_MC2_WORLD; }

  __aicore__ int32_t AllGather(Region x, Region y, AscendC::HcclDataType dtype, uint8_t k) {
    SelectTiling();
    return Checked(hccl_.template AllGather<false>(Address(x), Address(y), x.count / k, dtype, x.count, k));
  }

  __aicore__ int32_t AllReduce(Region x, Region y, AscendC::HcclDataType dtype, AscendC::HcclReduceOp op, uint8_t k) {
    SelectTiling();
    return Checked(hccl_.template AllReduce<false>(Address(x), Address(y), x.count / k, dtype, op, k));
  }

  __aicore__ int32_t ReduceScatter(Region x, Region y, AscendC::HcclDataType dtype, AscendC::HcclReduceOp op, uint8_t k) {
    SelectTiling();
    return Checked(hccl_.template ReduceScatter<false>(Address(x), Address(y), y.count / k, dtype, op, y.count, k));
  }

  __aicore__ int32_t AllToAll(Region x, Region y, AscendC::HcclDataType dtype, uint64_t count, uint8_t k) {
    SelectTiling();
    return Checked(hccl_.template AlltoAll<false>(Address(x), Address(y), count, dtype, count * k, k));
  }

  __aicore__ int32_t AllToAllV(Region x, Region y, AscendC::HcclDataType dtype, Region sc, Region sd, Region rc, Region rd, uint8_t k) {
    SelectTiling();
    // AlltoAllV takes scalar-local arrays, unlike AlltoAllvWrite's GM_ADDR.
    uint64_t sends[TL_MC2_WORLD], from[TL_MC2_WORLD], receives[TL_MC2_WORLD], to[TL_MC2_WORLD];
    for (int i = 0; i < TL_MC2_WORLD; ++i) {
      sends[i] = Entry(sc, i);
      from[i] = Entry(sd, i);
      receives[i] = Entry(rc, i);
      to[i] = Entry(rd, i);
      Require(from[i] <= x.count && sends[i] <= (x.count - from[i]) / k);
      Require(to[i] <= y.count && receives[i] <= (y.count - to[i]) / k);
      for (int j = 0; j < i; ++j)
        Require(!receives[i] || !receives[j] || to[j] + receives[j] * k <= to[i] || to[i] + receives[i] * k <= to[j]);
    }
    return Checked(hccl_.template AlltoAllV<false>(Address(x), sends, from, dtype, Address(y), receives, to, dtype, k));
  }

  __aicore__ int32_t AllToAllVWrite(Region x, Region offsets, Region sizes, uint64_t remote, uint64_t local) {
    SelectTiling();
    for (int i = 0; i < TL_MC2_WORLD; ++i) {
      auto start = Entry(offsets, i);
      auto size = i == Rank() ? local : Entry(sizes, i);
      Require(start <= x.count * x.width && size <= x.count * x.width - start);
    }
    return Checked(hccl_.template AlltoAllvWrite<false>(Address(x), Address(offsets), Address(sizes), remote, local));
  }

  __aicore__ void Commit(int32_t work) { hccl_.Commit(static_cast<AscendC::HcclHandle>(work)); }

  __aicore__ void Wait(int32_t work) {
    Require(hccl_.Wait(static_cast<AscendC::HcclHandle>(work)) == 0);
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(7);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(7);
  }

  __aicore__ void Finish() { hccl_.Finalize(); }

private:
  __aicore__ static void Require(bool ok) {
    if (!ok)
      trap();
  }

  __aicore__ void SelectTiling() {
    Require(next_ < TL_MC2_TASKS);
    Require(hccl_.SetCcTilingV2(sizeof(Mc2InitTiling) + next_ * sizeof(Mc2CcTiling)) == 0);
    ++next_;
  }

  __aicore__ static int32_t Checked(AscendC::HcclHandle work) {
    Require(work >= 0);
    return work;
  }

  __aicore__ uint64_t Entry(Region table, int i) const {
    return ::tl::read_gm_bypass_dcache(reinterpret_cast<__gm__ uint64_t*>(Address(table)) + i);
  }

  __aicore__ GM_ADDR Address(Region region) const {
    Require(region.index < 16 && region.width != 0 && launch_->gm[region.index] != 0);
    return reinterpret_cast<GM_ADDR>(launch_->gm[region.index] + region.offset * region.width);
  }

  static constexpr size_t kTilingBytes = sizeof(Mc2InitTiling) + TL_MC2_TASKS * sizeof(Mc2CcTiling);
  static_assert(kTilingBytes % sizeof(uint64_t) == 0);
  static constexpr size_t kTilingWords = kTilingBytes / sizeof(uint64_t);
  uint32_t next_ = 0;
  uint64_t tiling_[kTilingWords];
  static constexpr AscendC::HcclServerConfig kAiv0 = {AscendC::CoreType::ON_AIV, 0};
#if defined(TL_MC2_CCU)
  AscendC::Hccl<AscendC::HCCL_SERVER_TYPE_CCU, kAiv0> hccl_;
#else
  AscendC::Hccl<AscendC::HCCL_SERVER_TYPE_AICPU, kAiv0> hccl_;
#endif
  __gm__ const Launch* launch_;
};

} // namespace tl::dist_p0
