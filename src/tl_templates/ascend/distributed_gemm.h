#pragma once
#include "gemm.h"

namespace tl::dist_p0 {
// The simple 9.1 benchmark uses barriers within Cube instead of the
// original reusable L0 mutex protocol. AIV and Cube can still run in parallel.
template <int M, int K, int N, int TILE_K_SUB, bool TRANS_B, typename InT,
          typename AccumT>
__aicore__ inline void GemmConservative(__cc__ AccumT *acc, __cbuf__ InT *a,
                                        __cbuf__ InT *b, int clear, int offset,
                                        int unit) {
  ascend_gemm_l1<M, K, N, TILE_K_SUB, TRANS_B, InT, AccumT, false>(
      acc, a, b, clear, offset, unit);
}

} // namespace tl::dist_p0
