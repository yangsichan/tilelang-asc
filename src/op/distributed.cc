/*!
 * \file tl/op/distributed.cc
 * \brief Mesh and MC2 communication intrinsics for Ascend.
 */
#include <tvm/ir/op.h>
#include <tvm/tirx/op_attr_types.h>

namespace tvm {
namespace tl {
using tirx::CallEffectKind;
using tirx::TCallEffectKind;
using tirx::TScriptPrinterName;

// Communication operations describe observable effects even if the result or
// payload is empty. Be conservative about descriptor motion.
#define TL_DIST_OP(Name, Arity, Effect)                                         \
  TVM_REGISTER_OP("tl.distributed." Name)                                       \
      .set_attr<TScriptPrinterName>("TScriptPrinterName", "ascend_dist_" Name)   \
      .set_num_inputs(Arity)                                                    \
      .set_attr<TCallEffectKind>("TCallEffectKind",                             \
                                 Integer(CallEffectKind::Effect))

TL_DIST_OP("rank", 0, kPure);
TL_DIST_OP("world_size", 0, kPure);
TL_DIST_OP("remote", 2, kPure);
// Post-frontend descriptor: (GM base pointer, element offset, count, mask).
TL_DIST_OP("region", 4, kPure);

// Fixed-count collectives end in ranks, count, stride, repeat, commit.
// AllReduce and ReduceScatter also carry the reduction op after src and dst.
TL_DIST_OP("mc2_all_gather", 7, kOpaque);
TL_DIST_OP("mc2_all_reduce", 8, kOpaque);
TL_DIST_OP("mc2_reduce_scatter", 8, kOpaque);
TL_DIST_OP("mc2_all_to_all", 7, kOpaque);
TL_DIST_OP("mc2_all_to_all_varlen", 9, kOpaque); // src, dst, four tables, ranks, repeat, commit
TL_DIST_OP("mc2_all_to_all_v_write", 7, kOpaque); // src, two tables, offset, size, ranks, commit
TL_DIST_OP("mc2_commit", 1, kOpaque);
TL_DIST_OP("mc2_wait", 1, kOpaque);

TL_DIST_OP("aiv_pull", 2, kOpaque);
// Every CommRW submission and completion carries (workspace, lane, ...).
TL_DIST_OP("aiv_read", 5, kOpaque);
TL_DIST_OP("aiv_write", 5, kOpaque);
TL_DIST_OP("aiv_commit", 3, kOpaque);
TL_DIST_OP("aiv_drain", 4, kOpaque);
TL_DIST_OP("aiv_write_notify", 6, kOpaque);
TL_DIST_OP("aiv_write_value", 4, kOpaque);
TL_DIST_OP("aiv_read_signal", 1, kOpaque);
TL_DIST_OP("aiv_poll", 2, kOpaque);

#undef TL_DIST_OP
} // namespace tl
} // namespace tvm
