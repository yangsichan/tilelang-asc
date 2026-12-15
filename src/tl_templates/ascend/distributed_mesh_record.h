#pragma once

#include <stdint.h>

namespace tl::dist_mesh {
// Private CANN 9.1 AIV UB_MEM mesh ABI. Indices are device parameter IDs
// and communicator ranks, not physical device numbers or mesh coordinates.
constexpr uint32_t kMaxParams = 16;
constexpr uint32_t kMaxRanks = 16;
struct Window {
  uint64_t local;
  uint64_t bytes;
  // Zero means unregistered for this peer. Bounds use the conservative
  // minimum of all registered peer capacities and the local capacity.
  uint64_t peer[kMaxRanks];
};
struct Launch {
  int32_t rank;
  int32_t world;
  Window windows[kMaxParams];
};
static_assert(sizeof(Window) == 144 && sizeof(Launch) == 2312);
} // namespace tl::dist_mesh
