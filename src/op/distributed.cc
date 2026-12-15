/*!
 * \file tl/op/distributed.cc
 * \brief Peer, channel and Jetty communication intrinsics for Ascend.
 */
#include <tvm/ir/op.h>
#include <tvm/tirx/op_attr_types.h>

namespace tvm {
namespace tl {
using tirx::CallEffectKind;
using tirx::TCallEffectKind;
using tirx::TScriptPrinterName;

// Communication operations describe observable effects even if the result or
// payload is empty. Be conservative about descriptor motion in this pilot.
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
TL_DIST_OP("put", 2, kOpaque);
TL_DIST_OP("get", 2, kOpaque);
TL_DIST_OP("wait", 1, kOpaque);
TL_DIST_OP("put_signal", 4, kOpaque);
TL_DIST_OP("signal", 2, kOpaque);
TL_DIST_OP("wait_until", 2, kOpaque);

// Stage 1: generation signal with explicit request dependencies.
TL_DIST_OP("signal_epoch", -1, kOpaque);
TL_DIST_OP("wait_signal", -1, kOpaque);
// Stage 2: channel-level operations. The backend chooses submission policy.
TL_DIST_OP("hcomm_read", 2, kOpaque);
TL_DIST_OP("hcomm_write", 2, kOpaque);
TL_DIST_OP("hcomm_wait_visible", 1, kOpaque);
TL_DIST_OP("hcomm_wait_transport", 1, kOpaque);
TL_DIST_OP("hcomm_release", -1, kOpaque);
TL_DIST_OP("hcomm_notify", 2, kOpaque);
TL_DIST_OP("hcomm_poll", 2, kOpaque);
TL_DIST_OP("hcomm_read_signal", 1, kOpaque);
TL_DIST_OP("hcomm_quiet", 1, kOpaque);
TL_DIST_OP("hcomm_acquire", 1, kOpaque);
// Stage 3: target commands. Enqueue / doorbell / CQ waits remain distinct.
TL_DIST_OP("jetty_read", 2, kOpaque);
TL_DIST_OP("jetty_write", 2, kOpaque);
TL_DIST_OP("jetty_commit", 1, kOpaque);
TL_DIST_OP("jetty_commit_batch", -1, kOpaque);
TL_DIST_OP("jetty_wait", 1, kOpaque);
TL_DIST_OP("jetty_wait_transport", 1, kOpaque);
TL_DIST_OP("jetty_release", -1, kOpaque);
TL_DIST_OP("jetty_signal", 2, kOpaque);
TL_DIST_OP("jetty_poll", 2, kOpaque);
TL_DIST_OP("jetty_read_signal", 1, kOpaque);
TL_DIST_OP("jetty_quiet", 1, kOpaque);
TL_DIST_OP("jetty_acquire", 1, kOpaque);

// MC2 server-side task handles are separate from peer/Jetty Work.
TL_DIST_OP("mc2_all_gather", 3, kOpaque);
TL_DIST_OP("mc2_all_reduce", 4, kOpaque);
TL_DIST_OP("mc2_reduce_scatter", 4, kOpaque);
TL_DIST_OP("mc2_all_to_all", 4, kOpaque);
TL_DIST_OP("mc2_all_to_all_varlen", 7, kOpaque);
TL_DIST_OP("mc2_all_to_all_v_write", 5, kOpaque);
TL_DIST_OP("mc2_commit", 1, kOpaque);
TL_DIST_OP("mc2_wait", 1, kOpaque);

TL_DIST_OP("v3_pull", 2, kOpaque);
// Every CommRW submission and completion carries (workspace, lane, ...).
TL_DIST_OP("v3_read", 5, kOpaque);
TL_DIST_OP("v3_write", 5, kOpaque);
TL_DIST_OP("v3_commit", 3, kOpaque);
TL_DIST_OP("v3_drain", 4, kOpaque);
TL_DIST_OP("v3_write_notify", 6, kOpaque);
TL_DIST_OP("v3_write_value", 4, kOpaque);
TL_DIST_OP("v3_read_signal", 1, kOpaque);
TL_DIST_OP("v3_poll", 2, kOpaque);

#undef TL_DIST_OP
} // namespace tl
} // namespace tvm
