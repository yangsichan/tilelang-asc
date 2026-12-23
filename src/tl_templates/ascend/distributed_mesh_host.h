// HCCL windows and channel acquisition for a standalone mesh.
#pragma once

#include <acl/acl.h>
#include <hccl/hccl.h>
#include <hccl/hccl_comm.h>
#include <hccl/hccl_rank_graph.h>
#include <hccl/hccl_res.h>

#include "tl_templates/ascend/distributed_mesh_record.h"

#include <algorithm>
#include <climits>
#include <stdexcept>
#include <string>
#include <vector>

namespace tl::dist_mesh {
inline void mesh_require(bool cond, const char *msg) {
  if (!cond) throw std::runtime_error(msg);
}
inline void mesh_check(int status, const char *msg) {
  if (status != 0) throw std::runtime_error(std::string(msg) + ": " + std::to_string(status));
}
#define TL_MESH_CHECK(expr) mesh_check(static_cast<int>(expr), #expr)

inline Window source_windows(HcclComm comm, int rank, int world, uint64_t *peers,
                             uint64_t *ctp_handles, int lanes) {
  constexpr size_t min_bytes = 32;
  mesh_require(lanes >= 1 && lanes <= 32 && (ctp_handles || lanes == 1),
               "invalid CommRW lane count");
  mesh_require(world - 1 <= INT_MAX / lanes, "too many mesh channels");
  Window window{};
  peers[rank] = 0;
  void *local{};
  TL_MESH_CHECK(HcclGetHcclBuffer(comm, &local, &window.bytes));
  mesh_require(local && window.bytes >= min_bytes, "invalid local HCCL buffer");
  window.local = reinterpret_cast<uint64_t>(local);

  uint32_t *layers{}, layer_count{};
  TL_MESH_CHECK(HcclRankGraphGetLayers(comm, &layers, &layer_count));
  mesh_require(layers && layer_count, "empty HCCL rank graph");
  const std::vector<uint32_t> graph(layers, layers + layer_count);
  // One acquisition with repeated peer descriptors, using HCCL's default
  // non-shared queues. Separate acquisitions can return cached handles.
  const int count = (world - 1) * lanes;
  std::vector<HcclChannelDesc> desc(count);
  std::vector<ChannelHandle> channels(count);
  TL_MESH_CHECK(HcclChannelDescInit(desc.data(), desc.size()));
  for (int i = 0; i < world - 1; ++i) {
    const int peer = (static_cast<int64_t>(rank) + i + 1) % world;
    auto &d = desc[i];
    d.remoteRank = peer;
    d.channelProtocol = COMM_PROTOCOL_UB_MEM;
#ifdef TL_ASCEND_COMM_RW
    if (ctp_handles) {
      d.channelProtocol = COMM_PROTOCOL_UBC_CTP;
      d.notifyNum = 2;
    }
#endif
    bool found = false;
    for (uint32_t layer : graph) {
      CommLink *links{};
      uint32_t count{};
      TL_MESH_CHECK(HcclRankGraphGetLinks(comm, layer, rank, peer, &links, &count));
      mesh_require(links || !count, "invalid HCCL rank graph links");
      for (uint32_t j = 0; j < count; ++j) {
        if (links[j].linkAttr.linkProtocol != d.channelProtocol) continue;
        d.localEndpoint = links[j].srcEndpointDesc;
        d.remoteEndpoint = links[j].dstEndpointDesc;
        found = true;
        break;
      }
      if (found) break;
    }
    if (!found) throw std::runtime_error("no matching mesh link to peer " + std::to_string(peer));
  }
  for (int i = world - 1; i < count; ++i)
    desc[i] = desc[i % (world - 1)];
  TL_MESH_CHECK(HcclChannelAcquire(comm, COMM_ENGINE_AIV, desc.data(), desc.size(), channels.data()));
  for (int i = 0; i < count; ++i) {
    void *ptr{};
    uint64_t bytes{};
    TL_MESH_CHECK(HcclChannelGetHcclBuffer(comm, channels[i], &ptr, &bytes));
    const int peer = static_cast<int>(desc[i].remoteRank);
    mesh_require(ptr && bytes >= min_bytes, "invalid peer HCCL buffer");
    if (ctp_handles) {
      const int lane = i / (world - 1);
      mesh_require(!lane || peers[peer] == reinterpret_cast<uint64_t>(ptr),
                   "CommRW lanes disagree on registered peer base");
      ctp_handles[static_cast<size_t>(lane) * world + peer] = static_cast<uint64_t>(channels[i]);
    }
    peers[peer] = reinterpret_cast<uint64_t>(ptr);
    window.bytes = std::min(window.bytes, bytes);
  }
  return window;
}

#undef TL_MESH_CHECK
}  // namespace tl::dist_mesh
