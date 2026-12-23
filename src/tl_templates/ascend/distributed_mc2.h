#pragma once

#include <stddef.h>
#include <stdint.h>
#include <adv_api/hccl/hccl.h>
#include <adv_api/kernel_tiling.h>
#include "distributed_v3.h"

#ifndef TL_MC2_BLOCKS
#define TL_MC2_BLOCKS 1
#endif

namespace tl::dist_v3 {

// The first 144 bytes are the original single-block, pure MC2 ABI. Multi-block
// launches provide a zeroed uint64_t completion counter in GM. For a physical
// 1C2V launch, one arrival counter per block follows the completion counter.
// Window writes also require these counters for one block. The first 64-byte
// boundary after them holds four uint64 rows per write, one entry per peer,
// with each new table starting on a 64-byte boundary.
// AIV operations use the usual V3 peer rows and CommRW table after the mesh.
struct Launch {
  uint64_t context;
  uint64_t init_tiling;
  uint64_t gm[::tl::dist_mesh::kMaxParams];
  uint64_t release_flag;
  ::tl::dist_mesh::Launch mesh;
};
static_assert(offsetof(Launch, release_flag) == 144);
static_assert(offsetof(Launch, mesh) == 152 && sizeof(Launch) == 416);

struct CollectiveLayout {
  uint32_t ranks;
  uint64_t count;
  uint64_t stride;
  uint64_t repeat;
};

class Context : public AivContext {
#if defined(TL_MC2_MIXED)
  static constexpr bool kMixed = true;
  static constexpr bool kDual = TL_MC2_MIXED == 2;
#else
  static constexpr bool kMixed = false;
  static constexpr bool kDual = false;
#endif
#if defined(TL_MC2_SINGLE_ISSUER)
  static constexpr bool kSingleOwner = true;
#else
  static constexpr bool kSingleOwner = false;
#endif
  static constexpr bool kNeedsMesh = kMixed || TL_MC2_BLOCKS > 1;
  // A guarded owner can still have two participating AIVs. The single-block
  // ABI provides no GM counters, so a 1C2V pair synchronizes in hardware.
  static constexpr bool kUseEpoch = TL_MC2_BLOCKS > 1 && (!kSingleOwner || kDual);
  static constexpr bool kAllAivs = kDual ? (!kSingleOwner || TL_MC2_BLOCKS == 1)
                                          : (!kMixed && kUseEpoch);

public:
#ifdef TL_V3_COMM_RW
  using AivContext::Commit;
#endif

  __aicore__ explicit Context(__gm__ const Launch* launch, int world = 0)
      : active_(g_coreType == AscendC::AIV && AscendC::GetBlockIdx() == 0), launch_(launch) {
    Require(world == 0 || world == TL_MC2_WORLD);
    if (world || kNeedsMesh)
      InitMesh(&launch->mesh, TL_MC2_WORLD);
    // Only block 0 holds the HCCL handle and drives the collective.
    if (!active_)
      return;
    Require(launch_->context != 0 && launch_->init_tiling != 0);
    // InitV2 consumes scalar-local tiling.
    auto gm = reinterpret_cast<__gm__ const uint64_t*>(launch_->init_tiling);
    Require(launch_->init_tiling % sizeof(uint64_t) == 0);
    for (size_t i = 0; i < kTilingWords; ++i)
      tiling_[i] = gm[i];
    hccl_.InitV2(reinterpret_cast<GM_ADDR>(launch_->context), tiling_);
    Require(hccl_.GetRankDim() == TL_MC2_WORLD);
  }

  __aicore__ int Rank() {
    if constexpr (kNeedsMesh)
      return AivContext::Rank();
    return hccl_.GetRankId();
  }
  __aicore__ int WorldSize() const { return TL_MC2_WORLD; }

  template <bool commit = false>
  __aicore__ int32_t AllGather(Region x, Region y, AscendC::HcclDataType dtype, CollectiveLayout layout) {
    if (!BeginCollective<commit>())
      return 0;
    const auto k = CheckLayout(x, y, layout, false, true);
    return Track<commit>(hccl_.template AllGather<commit>(Address(x), Address(y), layout.count, dtype, layout.stride, k), k);
  }

  template <bool commit = false>
  __aicore__ int32_t AllReduce(Region x, Region y, AscendC::HcclDataType dtype, AscendC::HcclReduceOp op,
                               CollectiveLayout layout) {
    if (!BeginCollective<commit>())
      return 0;
    const auto k = CheckLayout(x, y, layout, false, false);
    return Track<commit>(hccl_.template AllReduce<commit>(Address(x), Address(y), layout.count, dtype, op, k), k);
  }

  template <bool commit = false>
  __aicore__ int32_t ReduceScatter(Region x, Region y, AscendC::HcclDataType dtype, AscendC::HcclReduceOp op,
                                   CollectiveLayout layout) {
    if (!BeginCollective<commit>())
      return 0;
    const auto k = CheckLayout(x, y, layout, true, false);
    return Track<commit>(hccl_.template ReduceScatter<commit>(Address(x), Address(y), layout.count, dtype, op,
                                                              layout.stride, k), k);
  }

  template <bool commit = false>
  __aicore__ int32_t AllToAll(Region x, Region y, AscendC::HcclDataType dtype, CollectiveLayout layout) {
    if (!BeginCollective<commit>())
      return 0;
    const auto k = CheckLayout(x, y, layout, true, true);
    return Track<commit>(hccl_.template AlltoAll<commit>(Address(x), Address(y), layout.count, dtype, layout.stride, k), k);
  }

  template <bool commit = false>
  __aicore__ int32_t AllToAllV(Region x, Region y, AscendC::HcclDataType dtype, Region sc, Region sd,
                               Region rc, Region rd, uint32_t ranks, uint64_t repeat) {
    if (!BeginCollective<true>())
      return 0;
    const auto k = CheckRounds(ranks, repeat);
    Require(sc.count == ranks && sd.count == ranks && rc.count == ranks && rd.count == ranks);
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
    return Track<commit>(hccl_.template AlltoAllV<commit>(Address(x), sends, from, dtype, Address(y), receives, to,
                                                          dtype, k), k);
  }

  template <bool commit = false>
  __aicore__ int32_t AllToAllVWrite(Region x, Region offsets, Region sizes, uint64_t remote, uint64_t local,
                                    uint32_t ranks) {
    if (!BeginCollective<true>())
      return 0;
    Require(ranks == TL_MC2_WORLD && offsets.count == ranks && sizes.count == ranks);
    // Use a constant upper bound. Bisheng lowers a variable-width product
    // overflow check to __multi3, which is unavailable on the vector core.
    Require(x.width != 0 && x.width <= sizeof(uint64_t) && x.count <= UINT64_MAX / sizeof(uint64_t));
    const uint64_t bytes = x.count * x.width;
    // The two CCU missions read one contiguous table starting at sendSizes.
    // Keep the public per-peer vectors independent and pack one private table
    // per request, including the second half of each transfer.
    constexpr uint64_t stride = (32 * TL_MC2_WORLD + 63) & ~uint64_t(63);
    const auto start_addr = reinterpret_cast<uint64_t>(CompletionFlag() + TL_MC2_BLOCKS + 1);
    auto table = reinterpret_cast<__gm__ uint64_t*>(((start_addr + 63) & ~uint64_t(63)) + writes_++ * stride);
    for (int i = 0; i < TL_MC2_WORLD; ++i) {
      auto start = Entry(offsets, i);
      auto size = i == Rank() ? local : Entry(sizes, i);
      Require(start <= bytes && size <= bytes - start && size <= UINT64_MAX - remote);
      auto first = size / 2;
      ::tl::write_gm_bypass_dcache(table + i, first);
      ::tl::write_gm_bypass_dcache(table + TL_MC2_WORLD + i, size - first);
      ::tl::write_gm_bypass_dcache(table + 2 * TL_MC2_WORLD + i, start);
      ::tl::write_gm_bypass_dcache(table + 3 * TL_MC2_WORLD + i, start + first);
    }
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    auto packed_offsets = reinterpret_cast<GM_ADDR>(table + 2 * TL_MC2_WORLD);
    return Track<commit>(hccl_.template AlltoAllvWrite<commit>(Address(x), packed_offsets,
                                                               reinterpret_cast<GM_ADDR>(table), remote, local));
  }

  __aicore__ void Commit(int32_t id) {
    BeforeCommit();
    if (!active_)
      return;
    Require(id >= 0 && id < issued_);
    auto& request = requests_[id];
    Require(request.committed < request.repeat);
    hccl_.Commit(request.handle);
    ++request.committed;
  }

  __aicore__ void Wait(int32_t id) {
    if (active_) {
      Require(id == next_wait_ && id < issued_);
      auto& request = requests_[id];
      Require(request.waited < request.committed);
      Require(hccl_.Wait(request.handle) == 0);
      if (++request.waited == request.repeat)
        ++next_wait_;
      AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    }
    if constexpr (kUseEpoch) {
      // One monotonically increasing epoch per Wait, including each repeat.
      // A late block may observe a later round before it starts polling.
      auto flag = CompletionFlag();
      ++wait_epoch_;
      if (active_) {
        ::tl::write_gm_bypass_dcache(flag, wait_epoch_);
      } else {
        WaitEpoch(flag, wait_epoch_);
      }
    } else if constexpr (kDual) {
      AscendC::SyncAll<true>();
      AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    }
    AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(7);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(7);
  }

  __aicore__ void Finish() {
    if (!active_)
      return;
    // Finalizing an uncommitted request can hang the server.
    Require(next_wait_ == issued_);
    hccl_.Finalize();
    AscendC::PipeBarrier<PIPE_ALL>();
  }

private:
  __aicore__ __gm__ uint64_t* CompletionFlag() const {
    Require(launch_->release_flag && launch_->release_flag % sizeof(uint64_t) == 0);
    return reinterpret_cast<__gm__ uint64_t*>(launch_->release_flag);
  }

  __aicore__ static void WaitEpoch(__gm__ uint64_t* flag, uint64_t epoch) {
    auto start = asc_get_system_cycle();
    while (::tl::read_gm_bypass_dcache(flag) < epoch)
      Require(asc_get_system_cycle() - start < 10000000000LL);
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
  }

  __aicore__ void BeforeCommit() {
    // A deferred producer can run on any AIV. Order its GM writes before
    // releasing the request.
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    if constexpr (kAllAivs) {
      AscendC::SyncAll<true>();
    } else if constexpr (kUseEpoch) {
      // SyncAll would include inactive AIVs here. T.Vector(1) participates
      // with sid 0 of each block. A guarded T.Vector(2) participates with
      // both sids of physical block 0 after logical block remapping.
      constexpr int participants = kDual ? 2 : TL_MC2_BLOCKS;
      auto flags = CompletionFlag();
      ++commit_epoch_;
      if (active_) {
        for (int i = 1; i < participants; ++i)
          WaitEpoch(flags + i, commit_epoch_);
      } else {
        const auto index = AscendC::GetBlockIdx() / (kDual ? 1 : 2);
        Require(index > 0 && index < participants);
        ::tl::write_gm_bypass_dcache(flags + index, commit_epoch_);
      }
    }
  }

  // Table-based operations read GM during preparation, even for deferred commits.
  template <bool sync_inputs>
  __aicore__ bool BeginCollective() {
    if constexpr (sync_inputs)
      BeforeCommit();
    if (!active_)
      return false;
    // The request and its tiling record share the same preparation index.
    Require(issued_ < TL_MC2_TASKS);
    Require(hccl_.SetCcTilingV2(sizeof(Mc2InitTiling) + issued_ * sizeof(Mc2CcTiling)) == 0);
    return true;
  }

  template <bool commit>
  __aicore__ int32_t Track(AscendC::HcclHandle work, uint8_t repeat = 1) {
    Require(work >= 0);
    requests_[issued_] = {work, repeat, commit ? repeat : uint8_t{0}, 0};
    return issued_++;
  }

  __aicore__ static uint8_t CheckRounds(uint32_t ranks, uint64_t repeat) {
    Require(ranks >= 2 && ranks == TL_MC2_WORLD);
    Require(repeat > 0 && repeat <= 255);
    return static_cast<uint8_t>(repeat);
  }

  __aicore__ static uint8_t CheckLayout(Region x, Region y, CollectiveLayout& layout,
                                       bool input_shards, bool output_shards) {
    const auto k = CheckRounds(layout.ranks, layout.repeat);
    // Bound the product before multiplying and check the final rank by division
    // to avoid overflowing on an arbitrary runtime stride.
    Require(layout.count > 0 && layout.count <= x.count / k && layout.count <= y.count / k);
    const uint64_t total = layout.count * k;
    if (input_shards || output_shards) {
      if (layout.stride == 0 && k > 1)
        layout.stride = total;
      const uint64_t pitch = layout.stride ? layout.stride : total;
      Require(pitch >= total);
      if (input_shards)
        Require(pitch <= (x.count - total) / (layout.ranks - 1));
      if (output_shards)
        Require(pitch <= (y.count - total) / (layout.ranks - 1));
    } else {
      Require(layout.stride == 0);
    }
    return k;
  }

  __aicore__ uint64_t Entry(Region table, int i) const {
    return ::tl::read_gm_bypass_dcache(reinterpret_cast<__gm__ uint64_t*>(Address(table)) + i);
  }

  __aicore__ GM_ADDR Address(Region region) const {
    Require(region.index < ::tl::dist_mesh::kMaxParams && region.width != 0 && launch_->gm[region.index] != 0);
    return reinterpret_cast<GM_ADDR>(launch_->gm[region.index] + region.offset * region.width);
  }

  struct Request {
    AscendC::HcclHandle handle;
    uint8_t repeat;
    uint8_t committed;
    uint8_t waited;
  };
  static_assert(TL_MC2_TASKS > 0 && TL_MC2_TASKS <= 8, "MC2 tiling offset table overflow");
  Request requests_[TL_MC2_TASKS];
  int32_t issued_ = 0;
  int32_t next_wait_ = 0;
  uint64_t wait_epoch_ = 0;
  uint64_t commit_epoch_ = 0;
  static constexpr size_t kTilingBytes = sizeof(Mc2InitTiling) + TL_MC2_TASKS * sizeof(Mc2CcTiling);
  static_assert(kTilingBytes % sizeof(uint64_t) == 0);
  static constexpr size_t kTilingWords = kTilingBytes / sizeof(uint64_t);
  uint32_t writes_ = 0;
  bool active_;
  uint64_t tiling_[kTilingWords];
  static constexpr AscendC::HcclServerConfig kAiv0 = {AscendC::CoreType::ON_AIV, 0};
#if defined(TL_MC2_CCU)
  AscendC::Hccl<AscendC::HCCL_SERVER_TYPE_CCU, kAiv0> hccl_;
#else
  AscendC::Hccl<AscendC::HCCL_SERVER_TYPE_AICPU, kAiv0> hccl_;
#endif
  __gm__ const Launch* launch_;
};

} // namespace tl::dist_v3
