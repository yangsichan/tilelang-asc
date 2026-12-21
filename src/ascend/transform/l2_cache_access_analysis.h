/*!
 * \file tl/ascend/transform/l2_cache_access_analysis.h
 * \brief Stage 1 of AutoL2Cache: collect and normalize every GM access.
 *
 * The stage runs on semantic tl.tileop.ascend_copy calls, before scheduling
 * lowers them to DMA intrinsics. It answers one question and nothing else:
 *
 *   which GM accesses does the kernel perform, what data do they touch, how
 *   many bytes do they move, and through which DMA path?
 *
 * It never decides a cache mode and it never proves reuse; that is
 * l2_cache_reuse_analysis.h. Every access whose region or footprint cannot be
 * resolved is kept, with the reason, so that a later stage can never mistake
 * an unanalyzed access for a one-pass stream.
 */

#ifndef TVM_TL_ASCEND_TRANSFORM_L2_CACHE_ACCESS_ANALYSIS_H_
#define TVM_TL_ASCEND_TRANSFORM_L2_CACHE_ACCESS_ANALYSIS_H_

#include "ascend/op/oob_padding.h"
#include "transform/common/constr_visitor.h"

#include <tvm/tirx/stmt.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_set>
#include <vector>

namespace tvm {
namespace tl {
namespace ascend {

using StorageSet = std::unordered_set<Var, ObjectPtrHash, ObjectPtrEqual>;

/*! \brief Annotation key of the L2 cache mode of an Ascend copy (an IntImm).
 *         The user sets it through T.copy, and AutoL2Cache sets it for a copy
 *         that has none. Lowering reads it; no other code needs to know which
 *         of the two wrote a value. */
constexpr const char *kL2CacheCtrlAnnotation = "l2_cache_ctrl";

/*! \brief What a GM access does to the data it touches. */
enum class AccessOperation {
  kLoad,
  kStore,
  kAtomic,
  kOther,
};

/*! \brief DMA route a GM access travels on. kUnknown covers every access that
 *         is not a modelled DMA copy, including scalar GM accesses. */
enum class AccessPath {
  kGMToUB,
  kUBToGM,
  kGMToL1,
  kL0CToGM,
  kUnknown,
};

const char *AccessOperationName(AccessOperation operation);
const char *AccessPathName(AccessPath path);

/*! \brief One GM access of a kernel. */
struct AccessSite {
  /*! \brief The tl.tileop.ascend_copy call of a DMA site; the rewrite target.
   *         Undefined for a scalar GM access, which has no mode operand. */
  Call call;
  /*! \brief Lexical order among all GM access sites of the function. */
  size_t order = 0;

  // ---- what is accessed ----------------------------------------------------
  AccessOperation operation = AccessOperation::kOther;
  AccessPath path = AccessPath::kUnknown;
  Buffer buffer; /*!< GM-side buffer */
  Var storage;   /*!< buffer->data; sites are compared by storage */

  // ---- where it executes ---------------------------------------------------
  // Instance variables of the site, outermost first. loop_extents and
  // loop_steps are parallel to loop_vars, block_extents to block_vars.
  std::vector<Var> loop_vars;
  std::vector<Var> block_vars;
  std::vector<PrimExpr> loop_mins;
  std::vector<PrimExpr> loop_extents;
  std::vector<Optional<PrimExpr>> loop_steps;
  std::vector<PrimExpr> block_extents;
  /*! \brief Innermost enclosing loop, used to bound a reuse interval. */
  Stmt innermost_loop;
  bool in_while = false;
  bool conditional = false;
  // Resolved guards on the path to the site. A footprint is computed only when
  // every guard has a supported exact execution-domain interpretation.
  std::vector<PrimExpr> guards;
  bool guards_resolved = true;
  /*! \brief Loop ranges, binds and guards on the path to the site. */
  ConstrSet ctx;

  // ---- region --------------------------------------------------------------
  Array<Range> region; /*!< GM-side ranges with scalar cells inlined */
  bool region_resolved =
      false; /*!< false when an index reads unresolved state */
  // Inclusive lower and exclusive upper bounds in the underlying storage's bit
  // coordinates. Unlike region, these bounds include elem_offset and strides,
  // so different Buffer views of one storage can be compared conservatively.
  PrimExpr storage_min_bit;
  PrimExpr storage_end_bit;
  bool storage_range_resolved = false;

  // ---- footprint -----------------------------------------------------------
  // Lower bounds in bytes; -1 when unknown.
  int64_t bytes_per_exec = -1;  /*!< one execution of the access */
  int64_t bytes_per_block = -1; /*!< one block, over all its loop iterations */
  int64_t footprint_bytes = -1; /*!< the whole launch, over all blocks */
  bool footprint_known = false;

  // ---- hint ----------------------------------------------------------------
  bool has_explicit_hint = false; /*!< carries a user l2_cache_ctrl */
  int explicit_mode = 0;

  /*! \brief Why the region or footprint is unresolved, when one of them is. */
  std::string note;
};

/*! \brief Every GM access of one PrimFunc. */
struct AccessCollection {
  std::vector<AccessSite> sites;
  // Storages touched outside any modelled access site: a raw GM pointer that an
  // opaque call may advance, a per-thread vector region, or a parameter the
  // user declared as possibly aliasing.
  StorageSet unmodeled_storages;

  /*! \brief Collect and normalize every GM access of \p func. */
  static AccessCollection Collect(const PrimFunc &func);
};

} // namespace ascend
} // namespace tl
} // namespace tvm

#endif // TVM_TL_ASCEND_TRANSFORM_L2_CACHE_ACCESS_ANALYSIS_H_
