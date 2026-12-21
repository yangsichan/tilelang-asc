/*!
 * \file tl/ascend/transform/l2_cache_analysis_util.h
 * \brief Small numeric and expression helpers shared by the AutoL2Cache stages.
 *
 * The helpers are header-only and stateless so that the collection stage and
 * the reuse stage cannot drift apart on what "a lower bound" or "a float node"
 * means.
 */

#ifndef TVM_TL_ASCEND_TRANSFORM_L2_CACHE_ANALYSIS_UTIL_H_
#define TVM_TL_ASCEND_TRANSFORM_L2_CACHE_ANALYSIS_UTIL_H_

#include "transform/common/constr_visitor.h"

#include <tvm/arith/analyzer.h>
#include <tvm/tirx/analysis.h>
#include <tvm/tirx/stmt_functor.h>

#include <cstdint>
#include <limits>

namespace tvm {
namespace tl {
namespace ascend {

/*! \brief Lower bound of \p expr under the facts in \p ana, or -1 when no
 *         positive lower bound is known. */
inline int64_t LowerBound(const PrimExpr &expr, arith::Analyzer *ana) {
  if (const int64_t *value = as_const_int(expr)) {
    return *value;
  }
  arith::ConstIntBound bound = ana->const_int_bound(expr);
  return bound->min_value > 0 ? bound->min_value : -1;
}

/*! \brief Add two lower bounds, propagating -1 and saturating. */
inline int64_t SaturatingAdd(int64_t a, int64_t b) {
  if (a < 0 || b < 0) {
    return -1;
  }
  if (a > std::numeric_limits<int64_t>::max() - b) {
    return std::numeric_limits<int64_t>::max();
  }
  return a + b;
}

/*! \brief Multiply two lower bounds, propagating -1 and saturating. */
inline int64_t SaturatingMul(int64_t a, int64_t b) {
  if (a < 0 || b < 0) {
    return -1;
  }
  if (a != 0 && b > std::numeric_limits<int64_t>::max() / a) {
    return std::numeric_limits<int64_t>::max();
  }
  return a * b;
}

/*! \brief Lower bound on the trip count of a loop, or -1 when unknown. */
inline int64_t TripCountLowerBound(const PrimExpr &extent,
                                   const Optional<PrimExpr> &step,
                                   arith::Analyzer *ana) {
  const int64_t trips = LowerBound(extent, ana);
  if (trips < 0) {
    return -1;
  }
  int64_t stride = 1;
  if (step.defined()) {
    const int64_t *value = as_const_int(step.value());
    if (value == nullptr || *value <= 0) {
      return -1;
    }
    stride = *value;
  }
  return trips / stride + (trips % stride != 0);
}

/*!
 * \brief Whether \p expr contains a float-typed node.
 *
 * The Z3 prover aborts the process on such a node instead of reporting an
 * unproved result, so callers must not hand one to it.
 */
inline bool HasFloatNode(const PrimExpr &expr) {
  bool has_float = false;
  PostOrderVisit(expr, [&](const ObjectRef &node) {
    if (const auto *prim = node.as<PrimExprNode>()) {
      has_float = has_float || prim->dtype.is_float();
    }
  });
  return has_float;
}

/*! \brief Whether any constraint can introduce a float into Z3's journal. */
inline bool HasFloatNode(const ConstrSet &ctx) {
  for (const Constr &constr : ctx.constrs_) {
    if (constr.kind == Constr::kBindRange) {
      if (HasFloatNode(constr.range->min) ||
          HasFloatNode(constr.range->extent)) {
        return true;
      }
    } else if (HasFloatNode(constr.value)) {
      return true;
    }
  }
  return false;
}

/*! \brief Whether \p expr reads \p var. */
inline bool UsesVar(const PrimExpr &expr, const Var &var) {
  bool found = false;
  PostOrderVisit(expr, [&](const ObjectRef &node) {
    if (const auto *read = node.as<VarNode>()) {
      found = found || GetRef<Var>(read).same_as(var);
    }
  });
  return found;
}

/*! \brief Whether no range of \p region reads any variable of \p vars. */
inline bool RegionIndependentOf(const Array<Range> &region,
                                const std::vector<Var> &vars) {
  for (const Range &range : region) {
    for (const Var &var : vars) {
      if (UsesVar(range->min, var) || UsesVar(range->extent, var)) {
        return false;
      }
    }
  }
  return true;
}

} // namespace ascend
} // namespace tl
} // namespace tvm

#endif // TVM_TL_ASCEND_TRANSFORM_L2_CACHE_ANALYSIS_UTIL_H_
