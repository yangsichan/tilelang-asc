#pragma once
#include "gemm.h"

namespace tl::distributed {
// Keep the barriers local to Cube so that AIV communication can overlap GEMM.
template <int M, int K, int N, int TILE_K_SUB, bool TRANS_B, typename InT,
          typename AccumT>
__aicore__ inline void GemmConservative(__cc__ AccumT *acc, __cbuf__ InT *a,
                                        __cbuf__ InT *b, int clear, int offset,
                                        int unit) {
  ascend_gemm_l1<M, K, N, TILE_K_SUB, TRANS_B, InT, AccumT, false>(
      acc, a, b, clear, offset, unit);
}

} // namespace tl::distributed
