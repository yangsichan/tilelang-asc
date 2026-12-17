#pragma once

#include <cstddef>
#include <cstdint>
#include <kernel_tiling/kernel_tiling.h>

namespace tl::mc2 {

struct Tiling {
  AscendC::tiling::Mc2InitTiling init;
  AscendC::tiling::Mc2CcTiling all_gather;
};

static_assert(offsetof(Tiling, all_gather) == 64 && sizeof(Tiling) == 576);

} // namespace tl::mc2

namespace tl::dist_p0 {

// The P0 exporter appends a pointer to this table after the kernel arguments.
struct Launch {
  uint64_t context;
  uint64_t init_tiling;
  uint64_t gm[16];
};

} // namespace tl::dist_p0
