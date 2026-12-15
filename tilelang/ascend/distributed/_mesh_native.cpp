// Narrow C ABI for the experimental Python mesh runtime (CANN 9.1).
#include "tl_templates/ascend/distributed_mesh_host.h"

#ifdef TL_ASCEND_CTP_ENTITIES
#include <hcomm/hcomm_res_entity_defs.h>
#endif

#include <cstdio>
#include <exception>

using tl::dist_p0_mesh::Launch;
using tl::dist_p0_mesh::Window;

static int mesh_windows(HcclComm comm, int rank, int world,
                               uint64_t *local, uint64_t *capacity, uint64_t *peers,
                               char *error, size_t error_size, uint64_t *ctp, int lanes = 1) {
  try {
    tl::dist_p0_mesh::mesh_require(rank >= 0 && rank < world && world >= 2 &&
                                    world <= static_cast<int>(tl::dist_p0_mesh::kMaxRanks),
                                    "invalid mesh rank/world");
    auto launch = tl::dist_p0_mesh::source_windows(comm, rank, world, 32, ctp, lanes);
    const auto &window = launch.windows[0];
    *local = window.local;
    *capacity = window.bytes;
    std::copy_n(window.peer, world, peers);
    return 0;
  } catch (const std::exception &exc) {
    std::snprintf(error, error_size, "%s", exc.what());
    return 1;
  } catch (...) {
    std::snprintf(error, error_size, "unknown UB_MEM initialization failure");
    return 1;
  }
}

extern "C" int tl_mesh_windows(HcclComm comm, int rank, int world,
                               uint64_t *local, uint64_t *capacity, uint64_t *peers,
                               char *error, size_t error_size) {
  return mesh_windows(comm, rank, world, local, capacity, peers, error, error_size, nullptr);
}

#ifdef TL_ASCEND_COMM_RW
extern "C" int tl_mesh_ctp_windows(HcclComm comm, int rank, int world,
                                   uint64_t *local, uint64_t *capacity, uint64_t *peers,
                                   char *error, size_t error_size, uint64_t *handles) {
  return mesh_windows(comm, rank, world, local, capacity, peers, error, error_size, handles);
}

extern "C" int tl_mesh_ctp_lanes(HcclComm comm, int rank, int world,
                                 uint64_t *local, uint64_t *capacity, uint64_t *peers,
                                 char *error, size_t error_size, uint64_t *handles, int lanes) {
  return mesh_windows(comm, rank, world, local, capacity, peers, error, error_size, handles, lanes);
}
#endif

#ifdef TL_ASCEND_CTP_ENTITIES
// Read only during binding. Distinct ChannelHandles can alias the same Jetty.
// CommRW uses QP 0 of the device ChannelEntity on Ascend 950.
extern "C" int tl_mesh_ctp_queue_ids(uint64_t handle, uint64_t *sq_addr, uint64_t *cq_addr) {
  ChannelEntity entity{};
  SqContext sq{};
  CqContext cq{};
  if (!handle || aclrtMemcpy(&entity, sizeof(entity), reinterpret_cast<const void *>(handle),
                             sizeof(entity), ACL_MEMCPY_DEVICE_TO_HOST) ||
      entity.protocol != COMM_PROTOCOL_UBC_CTP || !entity.sqNum || !entity.cqNum ||
      !entity.sqContextAddr || !entity.cqContextAddr ||
      aclrtMemcpy(&sq, sizeof(sq), entity.sqContextAddr, sizeof(sq), ACL_MEMCPY_DEVICE_TO_HOST) ||
      aclrtMemcpy(&cq, sizeof(cq), entity.cqContextAddr, sizeof(cq), ACL_MEMCPY_DEVICE_TO_HOST) ||
      sq.type != SQ_CONTEXT_TYPE_UB_JFS || cq.type != CQ_CONTEXT_TYPE_UB_JFC)
    return -1;
  *sq_addr = sq.contextInfo.ubJfs.sqVa;
  *cq_addr = cq.contextInfo.ubJfc.scqVa;
  return 0;
}
#endif

extern "C" size_t tl_mesh_record_size() { return sizeof(Launch); }

extern "C" int tl_mesh_write_record(void *record_dev, int rank, int world, size_t count,
                                     const uint64_t *locals, const uint64_t *sizes,
                                     const uint64_t *peers) {
  if (count > tl::dist_p0_mesh::kMaxParams || rank < 0 || rank >= world ||
      world < 2 || world > static_cast<int>(tl::dist_p0_mesh::kMaxRanks)) return 1;
  Launch record{};
  record.rank = rank;
  record.world = world;
  for (size_t i = 0; i < count; ++i) {
    record.windows[i].local = locals[i];
    record.windows[i].bytes = sizes[i];
    std::copy_n(peers + i * world, world, record.windows[i].peer);
  }
  return aclrtMemcpy(record_dev, sizeof(record), &record, sizeof(record), ACL_MEMCPY_HOST_TO_DEVICE);
}
