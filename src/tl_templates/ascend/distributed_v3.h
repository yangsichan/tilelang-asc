#pragma once

#include "dcache_bypass.h"
#include "distributed_gemm.h"
#include "distributed_mesh_record.h"
#include "kernel_operator.h"
#if defined(TL_V3_COMM_RW)
#include "hcomm/hcomm.h"
#endif

namespace tl::dist_v3 {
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
#endif

class AivContext {
  __gm__ const ::tl::dist_mesh::Launch *mesh_ = nullptr;

protected:
  // Pure single-block MC2 kernels use the legacy launch prefix without a mesh.
  __aicore__ AivContext() = default;

  __aicore__ void InitMesh(__gm__ const ::tl::dist_mesh::Launch *mesh, int world) {
    mesh_ = mesh;
    Require(WorldSize() == world && Rank() >= 0 && Rank() < world);
  }

  __aicore__ static void Require(bool ok) {
    if (!ok)
      trap();
  }

private:
  __aicore__ void Peer(int p) const {
    Require(p >= 0 && p < WorldSize() && p != Rank());
  }

  __aicore__ __gm__ const uint64_t *PeerRow(uint32_t index) const {
    auto table = reinterpret_cast<__gm__ const uint64_t *>(mesh_ + 1);
    return table + static_cast<uint64_t>(index) * WorldSize();
  }

#ifdef TL_V3_COMM_RW
  __aicore__ __gm__ const uint64_t *CommTable() const {
    return PeerRow(::tl::dist_mesh::kMaxParams);
  }
#endif

  // The host marks signal windows in the unused self peer entry.
  __aicore__ bool IsSignal(Region r) const {
    Require(r.index < ::tl::dist_mesh::kMaxParams);
    return PeerRow(r.index)[Rank()] == 1;
  }

  __aicore__ GM_ADDR Address(Region r, int peer = -1, bool ctp = false) const {
    Require(r.index < ::tl::dist_mesh::kMaxParams && r.width != 0);
    auto &window = mesh_->windows[r.index];
    uint64_t capacity = window.bytes / r.width;
    Require(r.offset <= capacity && r.count <= capacity - r.offset);
    uint64_t base = window.local;
    if (peer != -1) {
      Peer(peer);
      base = PeerRow(r.index)[peer];
      Require(base != 0);
#ifdef TL_V3_COMM_RW
      if (ctp) {
        auto table = CommTable();
        uint64_t local = table[0], remote = table[1 + peer];
        Require(remote && window.local >= local);
        base = remote + (window.local - local);
      }
#endif
    }
    return reinterpret_cast<GM_ADDR>(base + r.offset * r.width);
  }

public:
  __aicore__ AivContext(__gm__ const ::tl::dist_mesh::Launch *mesh, int world) {
    InitMesh(mesh, world);
  }
  __aicore__ int Rank() const { return mesh_->rank; }
  __aicore__ int WorldSize() const { return mesh_->world; }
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
    Require(IsSignal(slot) && slot.width == 8 && slot.count == 1);
    return ::tl::read_gm_bypass_dcache(
        reinterpret_cast<__gm__ uint64_t *>(Address(slot)));
  }

  __aicore__ void Poll(Region slot, uint64_t epoch) const {
    Require(IsSignal(slot) && slot.width == 8 && slot.count == 1 && epoch);
    auto flag = reinterpret_cast<__gm__ uint64_t *>(Address(slot));
    auto start = asc_get_system_cycle();
    while (::tl::read_gm_bypass_dcache(flag) != epoch)
      Require(asc_get_system_cycle() - start < 1000000000LL);
  }

#ifdef TL_V3_COMM_RW
private:
  AscendC::Hcomm<> comm_;
  __aicore__ uint64_t Bind(__ubuf__ uint8_t *ws, int lane, int p) {
    Peer(p);
    Require(lane >= 0 && lane < TL_V3_CTP_LANES);
    auto handles = CommTable() + 1 + WorldSize();
    auto ch = handles[static_cast<uint64_t>(lane) * WorldSize() + p];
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
  __aicore__ void Read(__ubuf__ uint8_t *ws, int lane, Remote r, Region x, int mode) {
    auto h = Bind(ws, lane, r.peer);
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
  __aicore__ void Write(__ubuf__ uint8_t *ws, int lane, Remote r, Region x, int mode) {
    auto h = Bind(ws, lane, r.peer);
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
  __aicore__ void Commit(__ubuf__ uint8_t *ws, int lane, int p) {
    auto h = Bind(ws, lane, p);
    Require(comm_.Commit(h) == 0);
  }
  __aicore__ void Drain(__ubuf__ uint8_t *ws, int lane, int p, bool reads) {
    auto h = Bind(ws, lane, p);
    Require(comm_.Drain(h) == 0);
    if (!reads)
      return;
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(7);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(7);
  }
  __aicore__ void WriteValue(__ubuf__ uint8_t *ws, int lane, Remote target,
                             uint64_t value) {
    auto h = Bind(ws, lane, target.peer);
    Require(target.region.width == 8 && target.region.count == 1 &&
            (value || !IsSignal(target.region)));
    Require(comm_.WriteValueNbi(h, Address(target.region, target.peer, true),
                                value) == 0);
  }
  __aicore__ void WriteNotify(__ubuf__ uint8_t *ws, int lane, Remote r, Region x,
                              Remote flag, uint64_t epoch) {
    auto h = Bind(ws, lane, r.peer);
    Require(epoch && flag.peer == r.peer && IsSignal(flag.region) && flag.region.width == 8 &&
            flag.region.count == 1);
    Require(comm_.WriteWithNotifyNbi(
                h, Address(r.region, r.peer, true), Address(x), Size(r, x),
                Address(flag.region, flag.peer, true), epoch) == 0);
  }
#endif
};

#ifndef TL_MC2_WORLD
using Launch = ::tl::dist_mesh::Launch;
using Context = AivContext;
#endif
} // namespace tl::dist_v3
