#pragma once

#include "dcache_bypass.h"
#include "distributed_gemm.h"
#include "distributed_mesh_record.h"
#include "kernel_operator.h"
#if defined(TL_V3_COMM_RW)
#include "hcomm/hcomm.h"
#endif

namespace tl::dist_p0 {
using Launch = ::tl::dist_p0_mesh::Launch;
struct Region {
  uint32_t index, width;
  uint64_t offset, count;
};
struct Remote {
  Region region;
  int32_t peer;
};

#ifdef TL_V3_COMM_RW
// Hcomm 9.2.1: ordered, fenced, no CQE except on the final request.
inline constexpr AscendC::UrmaWqeEntry kIntermediate = {5, 1, 0, 0, 0};
struct ExtendedLaunch {
  Launch mesh;
  uint64_t channels[16], bases[16], local;
};
#endif

class Context {
  __gm__ const Launch *launch_;

  __aicore__ static void Require(bool ok) {
    if (!ok)
      trap();
  }

  __aicore__ void Peer(int p) const {
    Require(p >= 0 && p < WorldSize() && p != Rank());
  }

  __aicore__ GM_ADDR Address(Region r, int peer = -1, bool ctp = false) const {
    Require(r.index < 16 && r.width != 0);
    auto &window = launch_->windows[r.index];
    uint64_t capacity = window.bytes / r.width;
    Require(r.offset <= capacity && r.count <= capacity - r.offset);
    uint64_t base = window.local;
    if (peer != -1) {
      Peer(peer);
      base = window.peer[peer];
      Require(base != 0);
#ifdef TL_V3_COMM_RW
      if (ctp) {
        auto ext = reinterpret_cast<__gm__ const ExtendedLaunch *>(launch_);
        Require(ext->bases[peer] && window.local >= ext->local);
        base = ext->bases[peer] + (window.local - ext->local);
      }
#endif
    }
    return reinterpret_cast<GM_ADDR>(base + r.offset * r.width);
  }

public:
  __aicore__ Context(__gm__ const Launch *launch, int world) : launch_(launch) {
    Require(WorldSize() == world && Rank() >= 0 && Rank() < world);
  }
  __aicore__ int Rank() const { return launch_->rank; }
  __aicore__ int WorldSize() const { return launch_->world; }
  __aicore__ void Finish() const {}

  template <typename T>
  __aicore__ void Pull(Remote src, __ubuf__ T *dst) const {
    Peer(src.peer);
    auto gm = Address(src.region, src.peer);
    uint64_t bytes = src.region.count * src.region.width;
    Require(bytes && bytes <= UINT32_MAX && !(bytes % 32) &&
            !(reinterpret_cast<uint64_t>(gm) % 32) &&
            !(reinterpret_cast<uint64_t>(dst) % 32));
    asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ int8_t *>(dst),
                         reinterpret_cast<__gm__ int8_t *>(gm),
                         static_cast<uint32_t>(bytes));
  }

  __aicore__ uint64_t ReadSignal(Region slot) const {
    Require(slot.width == 8 && slot.count == 1);
    return ::tl::read_gm_bypass_dcache(
        reinterpret_cast<__gm__ uint64_t *>(Address(slot)));
  }

  __aicore__ void Poll(Region slot, uint64_t epoch) const {
    Require(slot.width == 8 && slot.count == 1 && epoch);
    auto flag = reinterpret_cast<__gm__ uint64_t *>(Address(slot));
    auto start = asc_get_system_cycle();
    while (::tl::read_gm_bypass_dcache(flag) != epoch)
      Require(asc_get_system_cycle() - start < 1000000000LL);
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
  }

  __aicore__ void Acquire(Region region) const {
    auto p = Address(region);
    constexpr auto line = AscendC::CACHE_LINE_SIZE;
    auto bytes = region.count * region.width;
    Require(!(reinterpret_cast<uint64_t>(p) % line) && !(bytes % line));
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::GlobalTensor<uint8_t> range;
    range.SetGlobalBuffer(p);
    for (uint64_t offset = 0; offset < bytes; offset += line)
      AscendC::DataCacheCleanAndInvalid<uint8_t,
                                        AscendC::CacheLine::SINGLE_CACHE_LINE,
                                        AscendC::DcciDst::CACHELINE_OUT>(
          range[offset]);
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
  }

#ifdef TL_V3_COMM_RW
private:
  AscendC::Hcomm<> comm_;
  __aicore__ uint64_t Bind(__ubuf__ uint8_t *ws, int p) {
    Peer(p);
    auto ch =
        reinterpret_cast<__gm__ const ExtendedLaunch *>(launch_)->channels[p];
    Require(ch && !(reinterpret_cast<uint64_t>(ws) % 32) &&
            comm_.Init(ws, 512) == 0);
    return ch;
  }
  __aicore__ static uint64_t Size(Remote r, Region x) {
    Require(r.region.width == x.width && r.region.count == x.count && x.count &&
            x.count <= (256ULL << 20) / x.width);
    return x.count * x.width;
  }

public:
  __aicore__ void Read(__ubuf__ uint8_t *ws, Remote r, Region x, int mode) {
    auto h = Bind(ws, r.peer);
    auto dst = Address(x), src = Address(r.region, r.peer, true);
    auto n = Size(r, x);
    if (mode == 1)
      Require(comm_.ReadNbi(h, dst, src, n) == 0);
    else if (mode == 2)
      Require(comm_.ReadNbi<false>(h, dst, src, n) == 0);
    else
      Require(comm_.ReadNbi<false, PIPE_S, PIPE_MTE3, kIntermediate>(
                  h, dst, src, n) == 0);
  }
  __aicore__ void Write(__ubuf__ uint8_t *ws, Remote r, Region x, int mode) {
    auto h = Bind(ws, r.peer);
    auto src = Address(x), dst = Address(r.region, r.peer, true);
    auto n = Size(r, x);
    if (mode == 1)
      Require(comm_.WriteNbi(h, dst, src, n) == 0);
    else if (mode == 2)
      Require(comm_.WriteNbi<false>(h, dst, src, n) == 0);
    else
      Require(comm_.WriteNbi<false, PIPE_S, PIPE_MTE3, kIntermediate>(
                  h, dst, src, n) == 0);
  }
  __aicore__ void Commit(__ubuf__ uint8_t *ws, int p) {
    auto h = Bind(ws, p);
    Require(comm_.Commit(h) == 0);
  }
  __aicore__ void Drain(__ubuf__ uint8_t *ws, int p) {
    auto h = Bind(ws, p);
    Require(comm_.Drain(h) == 0);
  }
  __aicore__ void WriteValue(__ubuf__ uint8_t *ws, Remote target,
                             uint64_t value) {
    auto h = Bind(ws, target.peer);
    Require(target.region.width == 8 && target.region.count == 1);
    Require(comm_.WriteValueNbi(h, Address(target.region, target.peer, true),
                                value) == 0);
  }
  __aicore__ void Notify(__ubuf__ uint8_t *ws, Remote flag, uint64_t epoch) {
    Require(epoch);
    WriteValue(ws, flag, epoch);
  }
  __aicore__ void WriteNotify(__ubuf__ uint8_t *ws, Remote r, Region x,
                              Remote flag, uint64_t epoch) {
    auto h = Bind(ws, r.peer);
    Require(epoch && flag.peer == r.peer && flag.region.width == 8 &&
            flag.region.count == 1);
    Require(comm_.WriteWithNotifyNbi(
                h, Address(r.region, r.peer, true), Address(x), Size(r, x),
                Address(flag.region, flag.peer, true), epoch) == 0);
  }
#ifdef TL_V3_BATCH
private:
  // The verifier allows one live batch, backed by a single registered arena.
  AscendC::BatchHandle<uint64_t> batch_{};
  int batch_peer_ = -1;
  __aicore__ void Stage(__ubuf__ uint8_t *ws, int peer, GM_ADDR addr) {
    if (batch_peer_ == -1) {
      auto channel = Bind(ws, peer);
      AscendC::LocalTensor<uint8_t> buf(
          AscendC::TPosition::VECCALC,
          static_cast<uint32_t>(reinterpret_cast<uint64_t>(ws)), 512);
      batch_ = comm_.MakeBatchHandle(channel, buf, 512, addr);
      batch_peer_ = peer;
    }
    Require(peer == batch_peer_);
  }

public:
  __aicore__ void BatchRead(__ubuf__ uint8_t *ws, Remote r, Region x) {
    auto src = Address(r.region, r.peer, true);
    Stage(ws, r.peer, src);
    Require(comm_.ReadNbi(batch_, Address(x), src,
                          static_cast<uint32_t>(Size(r, x))) == 0);
  }
  __aicore__ void BatchWrite(__ubuf__ uint8_t *ws, Remote r, Region x) {
    auto dst = Address(r.region, r.peer, true);
    Stage(ws, r.peer, dst);
    Require(comm_.WriteNbi(batch_, dst, Address(x),
                           static_cast<uint32_t>(Size(r, x))) == 0);
  }
  __aicore__ void BatchCommit(__ubuf__ uint8_t *, int peer) {
    Require(peer == batch_peer_ && comm_.BatchCommit(batch_) == 0);
  }
  __aicore__ void BatchDrain(__ubuf__ uint8_t *, int peer) {
    Require(peer == batch_peer_ && comm_.Drain(batch_) == 0);
    batch_peer_ = -1;
  }
#endif
#endif
};
} // namespace tl::dist_p0
