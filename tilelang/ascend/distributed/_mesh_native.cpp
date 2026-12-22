// Narrow C ABI for the experimental Python mesh runtime (CANN 9.1).
#include "tl_templates/ascend/distributed_mesh_host.h"

#ifdef TL_ASCEND_CTP_ENTITIES
#include <hcomm/hcomm_res_entity_defs.h>
#endif

#include <cstdio>
#include <cstring>
#include <exception>
#include <memory>
#include <new>

using tl::dist_mesh::Launch;

// HcclCommInitAll cannot select an accelerator per group. Use the SDK's
// initializer so the config layout and defaults follow the installed CANN.
extern "C" size_t tl_mesh_root_bytes() { return sizeof(HcclRootInfo); }

extern "C" int tl_mesh_init_rank(uint32_t world, const HcclRootInfo *root,
                                 uint32_t rank, uint32_t mode, HcclComm *comm) {
  HcclCommConfig config{};
  HcclCommConfigInit(&config);
  config.hcclOpExpansionMode = mode;
  return HcclCommInitRootInfoConfig(world, root, rank, &config, comm);
}

static int mesh_windows(HcclComm comm, int rank, int world,
                               uint64_t *local, uint64_t *capacity, uint64_t *peers,
                               char *error, size_t error_size, uint64_t *ctp, int lanes = 1) {
  try {
    tl::dist_mesh::mesh_require(rank >= 0 && rank < world && world >= 2, "invalid mesh rank/world");
    const auto window = tl::dist_mesh::source_windows(comm, rank, world, 32, peers, ctp, lanes);
    *local = window.local;
    *capacity = window.bytes;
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
// Read only during binding. Distinct ChannelHandles can alias the same physical queue.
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

extern "C" size_t tl_mesh_record_bytes(int world) {
  return world < 2 ? 0 : sizeof(Launch) + sizeof(uint64_t) * tl::dist_mesh::kMaxParams * world;
}

extern "C" int tl_mesh_write_record(void *record_dev, int rank, int world, size_t count,
                                     const uint64_t *locals, const uint64_t *sizes,
                                     const uint64_t *peers) {
  if (count > tl::dist_mesh::kMaxParams || rank < 0 || rank >= world || world < 2) return 1;
  Launch record{};
  record.rank = rank;
  record.world = world;
  for (size_t i = 0; i < count; ++i) {
    record.windows[i].local = locals[i];
    record.windows[i].bytes = sizes[i];
  }
  const size_t bytes = tl_mesh_record_bytes(world);
  std::unique_ptr<uint8_t[]> data(new (std::nothrow) uint8_t[bytes]());
  if (!data) return 1;
  std::memcpy(data.get(), &record, sizeof(record));
  std::memcpy(data.get() + sizeof(record), peers, count * world * sizeof(uint64_t));
  return aclrtMemcpy(record_dev, bytes, data.get(), bytes, ACL_MEMCPY_HOST_TO_DEVICE);
}
