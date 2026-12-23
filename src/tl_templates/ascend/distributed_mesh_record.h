#pragma once

#include <stdint.h>

namespace tl::dist_mesh {
// Indices are device parameter IDs and communicator ranks.
constexpr uint32_t kMaxParams = 16;
struct Window {
  uint64_t local;
  uint64_t bytes;
};
// Followed by uint64_t peers[kMaxParams][world]. The self slot marks
// signal windows. Optional CommRW data follows the table in this order:
// local base, peer bases[world], channel handles[lanes][world].
struct Launch {
  int32_t rank;
  int32_t world;
  Window windows[kMaxParams];
};
static_assert(sizeof(Window) == 16 && sizeof(Launch) == 264);
} // namespace tl::dist_mesh
