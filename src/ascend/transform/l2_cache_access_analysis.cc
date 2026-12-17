/*!
 * \file tl/ascend/transform/l2_cache_access_analysis.cc
 * \brief Stage 1 of AutoL2Cache: collect and normalize every GM access.
 *
 * The file is one pipeline, in program order, and each section has a single
 * job:
 *
 *   1. integer bounds        lower bounds and saturating arithmetic
 *   2. loop-carried stores   scalar cells stored inside each loop body
 *   3. scalar state          which scalar cell holds which trusted value
 *   4. index resolver        inline trusted state into an index expression
 *   5. site collector        the visitor that records and resolves sites
 *   6. footprint             per-execution, per-block and per-launch bytes
 *
 * AccessCollection::Collect at the bottom wires them together. Reuse proofs
 * and cache-mode decisions live in l2_cache_reuse_analysis.cc and
 * l2_cache_policy.cc; nothing here decides a mode.
 */

#include "ascend/transform/l2_cache_access_analysis.h"
#include "ascend/transform/l2_cache_analysis_util.h"

#include "ascend/op/builtin.h"
#include "ascend/op/copy.h"
#include "op/builtin.h"
#include "op/utils.h"

#include <tvm/arith/analyzer.h>
#include <tvm/ir/cast.h>
#include <tvm/tirx/analysis.h>
#include <tvm/tirx/op.h>
#include <tvm/tirx/stmt_functor.h>

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace tvm {
namespace tl {
namespace ascend {

using namespace tirx;

namespace {

// ============================================================================
// 1. Integer bounds
// ============================================================================
//
// LowerBound, the saturating arithmetic and TripCountLowerBound live in
// l2_cache_analysis_util.h so that the reuse stage computes bounds the same
// way this stage does.
/*! \brief A single-cell buffer in scope local or local.var, i.e. a T.alloc_var
 *         cell. */
bool IsScalarBuffer(const Buffer &buffer) {
  if (buffer.scope() != "local" && buffer.scope() != "local.var") {
    return false;
  }
  if (!buffer->dtype.is_scalar() || buffer->shape.empty()) {
    return false;
  }
  for (const PrimExpr &dim : buffer->shape) {
    const int64_t *size = as_const_int(dim);
    if (size == nullptr || *size != 1) {
      return false;
    }
  }
  return true;
}

// ============================================================================
// 2. Loop-carried stores
// ============================================================================

using LoopStoreMap =
    std::unordered_map<Stmt, StorageSet, ObjectPtrHash, ObjectPtrEqual>;

/*! \brief Record, per loop statement, the scalar cells its body stores. */
class LoopCarriedStoreCollector : public StmtExprVisitor {
public:
  static LoopStoreMap Collect(const Stmt &body) {
    LoopCarriedStoreCollector collector;
    collector(body);
    return std::move(collector.stored_in_loop_);
  }

private:
  /*! \brief Visit the body of \p op with \p loop on the loop stack. The caller
   *         passes the handle because GetRef needs it spelled out. */
  template <typename LoopNode>
  void VisitLoop(Stmt loop, const LoopNode *op) {
    loops_.push_back(loop);
    StmtExprVisitor::VisitStmt_(op);
    loops_.pop_back();
  }

  void VisitStmt_(const ForNode *op) final { VisitLoop(GetRef<For>(op), op); }

  void VisitStmt_(const WhileNode *op) final {
    VisitLoop(GetRef<While>(op), op);
  }

  void VisitStmt_(const BufferStoreNode *op) final {
    if (IsScalarBuffer(op->buffer)) {
      for (const Stmt &loop : loops_) {
        stored_in_loop_[loop].insert(op->buffer->data);
      }
    }
    StmtExprVisitor::VisitStmt_(op);
  }

  std::vector<Stmt> loops_;
  LoopStoreMap stored_in_loop_;
};

/*! \brief Identity map from a variable to an expression. */
using VarMap = std::unordered_map<Var, PrimExpr, ObjectPtrHash, ObjectPtrEqual>;

// ============================================================================
// 3. Scalar state
// ============================================================================

/*! \brief Last value stored into a scalar cell, and the loop depth of that
 *         store. An unset value is unknown. */
struct ScalarValue {
  std::optional<PrimExpr> value;
  size_t depth = 0;
};

using ScalarMap =
    std::unordered_map<Var, ScalarValue, ObjectPtrHash, ObjectPtrEqual>;

/*!
 * \brief Which scalar cell holds which value, and whether that value can be
 *        trusted at the current point.
 *
 * A value read from a cell is trusted only while no loop that encloses the
 * read but not the store writes the cell. Such a loop makes the read observe
 * the value of an earlier iteration, or the initial value. Once the loop is
 * left, no value the loop wrote is trusted either.
 */
class ScalarState {
public:
  explicit ScalarState(const LoopStoreMap &stored_in_loop)
      : stored_in_loop_(stored_in_loop) {}

  void PushLoop(const Stmt &loop) { loops_.push_back(loop); }

  /*! \brief Leave \p loop. A cell its body wrote then holds the value of an
   *         earlier iteration at every point outside the loop, so that value
   *         is no longer trusted. */
  void LeaveLoop(const Stmt &loop) {
    loops_.pop_back();
    auto it = stored_in_loop_.find(loop);
    if (it == stored_in_loop_.end()) {
      return;
    }
    for (const Var &cell : it->second) {
      Invalidate(cell);
    }
  }

  size_t depth() const { return loops_.size(); }

  /*! \brief Record a store of \p value, which is unset when unknown. */
  void Store(const Var &cell, std::optional<PrimExpr> value) {
    values_[cell] = ScalarValue{std::move(value), loops_.size()};
  }

  /*! \brief Record that \p cell was written with an unknown value. */
  void Invalidate(const Var &cell) { Store(cell, std::nullopt); }

  ScalarMap Save() const { return values_; }

  /*! \brief Reset the tracked values to a saved state. The loop stack is
   *         unchanged: only the values a branch wrote are rolled back. */
  void Restore(const ScalarMap &state) { values_ = state; }

  /*! \brief The tracked state of \p cell, or unset when it is untracked. */
  std::optional<ScalarValue> Find(const Var &cell) const {
    auto it = values_.find(cell);
    if (it == values_.end()) {
      return std::nullopt;
    }
    return it->second;
  }

  /*!
   * \brief Whether a loop that encloses the current point but not the store
   *        that produced \p cell's value also stores \p cell.
   *
   * \param store_depth Loop depth at which that value was stored.
   */
  bool HasLoopCarriedHazard(const Var &cell, size_t store_depth) const {
    for (size_t i = store_depth; i < loops_.size(); ++i) {
      auto it = stored_in_loop_.find(loops_[i]);
      if (it != stored_in_loop_.end() && it->second.count(cell) > 0) {
        return true;
      }
    }
    return false;
  }

  /*!
   * \brief Merge the states of the two branches of an if into the state after
   *        it, starting from the state \p before on entry.
   *
   * A cell only one branch wrote keeps the entry value on the other path. That
   * entry value is only usable when it is itself trusted at the merge point.
   */
  void MergeBranches(const ScalarMap &before, const ScalarMap &then_state,
                     const ScalarMap &else_state,
                     const std::optional<PrimExpr> &cond) {
    // A cell only the else branch wrote is absent from then_state, so the
    // merge walks the union of both branch states.
    std::unordered_set<Var, ObjectPtrHash, ObjectPtrEqual> cells;
    for (const auto &entry : then_state) {
      cells.insert(entry.first);
    }
    for (const auto &entry : else_state) {
      cells.insert(entry.first);
    }
    for (const Var &cell : cells) {
      const std::optional<ScalarValue> then_entry = FindIn(then_state, cell);
      const std::optional<ScalarValue> else_entry = FindIn(else_state, cell);
      const std::optional<ScalarValue> before_entry = FindIn(before, cell);
      const bool then_changed = Changed(then_entry, before_entry);
      const bool else_changed = Changed(else_entry, before_entry);
      if (!then_changed && !else_changed) {
        continue;
      }
      if (then_changed && else_changed) {
        Store(cell, MergeValues(cond, ValueOf(then_entry), ValueOf(else_entry)));
        continue;
      }
      if (!before_entry.has_value() ||
          HasLoopCarriedHazard(cell, before_entry->depth)) {
        Invalidate(cell);
        continue;
      }
      Store(cell, then_changed
                      ? MergeValues(cond, ValueOf(then_entry),
                                    before_entry->value)
                      : MergeValues(cond, before_entry->value,
                                    ValueOf(else_entry)));
    }
  }

private:
  static std::optional<ScalarValue> FindIn(const ScalarMap &state,
                                           const Var &cell) {
    auto it = state.find(cell);
    if (it == state.end()) {
      return std::nullopt;
    }
    return it->second;
  }

  /*! \brief The value of an entry, or unset when the cell is untracked. */
  static std::optional<PrimExpr> ValueOf(const std::optional<ScalarValue> &entry) {
    return entry.has_value() ? entry->value : std::nullopt;
  }

  /*! \brief Whether \p entry differs from \p before. Both describe the same
   *         cell, so an absent entry is an untracked value at depth 0. */
  static bool Changed(const std::optional<ScalarValue> &entry,
                      const std::optional<ScalarValue> &before) {
    const ScalarValue lhs = entry.value_or(ScalarValue{});
    const ScalarValue rhs = before.value_or(ScalarValue{});
    return lhs.depth != rhs.depth || !SameValue(lhs.value, rhs.value);
  }

  static bool SameValue(const std::optional<PrimExpr> &a,
                        const std::optional<PrimExpr> &b) {
    if (a.has_value() != b.has_value()) {
      return false;
    }
    return !a.has_value() || ExprDeepEqual()(a.value(), b.value());
  }

  static std::optional<PrimExpr> MergeValues(
      const std::optional<PrimExpr> &cond, const std::optional<PrimExpr> &a,
      const std::optional<PrimExpr> &b) {
    if (!a.has_value() || !b.has_value()) {
      return std::nullopt;
    }
    if (ExprDeepEqual()(a.value(), b.value())) {
      return a;
    }
    if (!cond.has_value()) {
      return std::nullopt;
    }
    return Select(cond.value(), a.value(), b.value());
  }

  const LoopStoreMap &stored_in_loop_;
  std::vector<Stmt> loops_;
  ScalarMap values_;
};

// ============================================================================
// 4. Index resolver
// ============================================================================

/*!
 * \brief Inline the trusted scalar state and bind definitions of an index
 *        expression.
 *
 * The result is either an expression over instance variables and launch-wide
 * constants, or unresolved. Unresolved is a verdict, not an error: the site
 * keeps its path default.
 */
class IndexResolver : public ExprMutator {
public:
  /*!
   * \param state Scalar state at the site.
   * \param block_binds Iteration variables of enclosing realized blocks.
   * \param constrs Constraint stack of the visitor at the site.
   * \param params Scalar parameters of the function; launch-wide constants.
   * \param unmodeled Storages read outside DMA copies, extended in place.
   */
  IndexResolver(const ScalarState &state, const VarMap &block_binds,
                const std::vector<Constr> &constrs, const StorageSet &params,
                StorageSet *unmodeled)
      : state_(state), block_binds_(block_binds), constrs_(constrs),
        params_(params), unmodeled_(unmodeled) {}

  /*! \brief \p expr with trusted values inlined, or unset when \p expr reads
   *         state that cannot be resolved. */
  static std::optional<PrimExpr> Resolve(const PrimExpr &expr,
                                         const ScalarState &state,
                                         const VarMap &block_binds,
                                         const std::vector<Constr> &constrs,
                                         const StorageSet &params,
                                         StorageSet *unmodeled) {
    IndexResolver resolver(state, block_binds, constrs, params, unmodeled);
    PrimExpr resolved = resolver(expr);
    if (resolver.unresolved_) {
      return std::nullopt;
    }
    return resolved;
  }

  PrimExpr VisitExpr_(const VarNode *op) final {
    Var var = GetRef<Var>(op);
    if (params_.count(var) > 0 || IsInstanceVar(var)) {
      return var;
    }
    // A bind is a definition: begin = idx[0] arrives here as `begin`, so the
    // cell read and its loop-carried hazard are only visible by following it.
    const std::optional<PrimExpr> definition = FindBind(var);
    if (!definition.has_value() || resolving_.count(var) > 0) {
      unresolved_ = true;
      return var;
    }
    resolving_.insert(var);
    PrimExpr resolved = (*this)(definition.value());
    resolving_.erase(var);
    return resolved;
  }

  PrimExpr VisitExpr_(const BufferLoadNode *op) final {
    PrimExpr load = ExprMutator::VisitExpr_(op);
    if (IsGlobalBuffer(op->buffer)) {
      // An index that reads GM is a data-dependent access the region prover
      // cannot model, so the storage stays opaque for every other site too.
      unmodeled_->insert(op->buffer->data);
    }
    if (!IsScalarBuffer(op->buffer)) {
      // A UB array read, such as a gather index table, is data-dependent.
      unresolved_ = true;
      return load;
    }
    const Var cell = op->buffer->data;
    const std::optional<ScalarValue> state = state_.Find(cell);
    if (!state.has_value() || !state->value.has_value() ||
        state_.HasLoopCarriedHazard(cell, state->depth)) {
      unresolved_ = true;
      return load;
    }
    return state->value.value();
  }

  PrimExpr VisitExpr_(const CallNode *op) final {
    PrimExpr call = ExprMutator::VisitExpr_(op);
    if (SideEffect(GetRef<PrimExpr>(op)) > CallEffectKind::kPure) {
      unresolved_ = true;
    }
    return call;
  }

private:
  using VarSet = std::unordered_set<Var, ObjectPtrHash, ObjectPtrEqual>;

  /*! \brief Whether \p var is a loop variable or a launch dimension, which
   *         the constraint stack holds as a range. */
  bool IsInstanceVar(const Var &var) const {
    for (const Constr &constr : constrs_) {
      if (constr.kind == Constr::kBindRange && constr.var.same_as(var)) {
        return true;
      }
    }
    return false;
  }

  /*! \brief The value \p var is bound to at the current point, innermost
   *         first, or unset when it is not bound here. */
  std::optional<PrimExpr> FindBind(const Var &var) const {
    auto block_bind = block_binds_.find(var);
    if (block_bind != block_binds_.end()) {
      return block_bind->second;
    }
    for (auto it = constrs_.rbegin(); it != constrs_.rend(); ++it) {
      if (it->kind == Constr::kBindValue && it->var.same_as(var)) {
        return it->value;
      }
    }
    return std::nullopt;
  }

  bool unresolved_ = false;
  const ScalarState &state_;
  const VarMap &block_binds_;
  const std::vector<Constr> &constrs_;
  const StorageSet &params_;
  StorageSet *unmodeled_;
  VarSet resolving_;
};

// ============================================================================
// 5. Site collector
// ============================================================================

/*! \brief One loop or kernel-launch dimension enclosing the current point. */
struct LoopFrame {
  Stmt node;
  Optional<Var> var;         // undefined for a while loop
  Optional<PrimExpr> min;    // undefined for a while loop
  Optional<PrimExpr> extent; // undefined for a while loop
  Optional<PrimExpr> step;
  bool is_while = false;
};

struct BlockFrame {
  Var var;
  PrimExpr extent;
  bool is_subcore = false;
};

// Defined in section 6; the collector schedules it after its walk.
void ComputeFootprint(AccessSite *site);

/*! \brief The DMA path of a copy, in the vocabulary of this analysis. */
AccessPath ToAccessPath(DMAPath path) {
  switch (path) {
  case DMAPath::kGMToUB:
    return AccessPath::kGMToUB;
  case DMAPath::kGMToL1:
    return AccessPath::kGMToL1;
  case DMAPath::kUBToGM:
    return AccessPath::kUBToGM;
  case DMAPath::kL0CToGM:
    return AccessPath::kL0CToGM;
  case DMAPath::kNone:
  case DMAPath::kL1ToL0A:
  case DMAPath::kL1ToL0B:
  case DMAPath::kL1ToL0ASF:
  case DMAPath::kL1ToL0BSF:
  case DMAPath::kL0CToUB:
  case DMAPath::kUBToL1:
    return AccessPath::kUnknown;
  }
  return AccessPath::kUnknown;
}

/*!
 * \brief Collect every GM access site of a kernel.
 *
 * The collector walks the kernel once. On the way it keeps the loop stack for
 * the scalar state and the constraint stack of ConstrVisitor for the proofs;
 * at every DMA copy it records a site and resolves its GM-side region. A GM
 * access that is not a modelled DMA copy is recorded as a site with an
 * unresolved region, so that no later stage can read its absence as a proof.
 */
class SiteCollector : public ConstrVisitor {
public:
  SiteCollector(const LoopStoreMap &stored_in_loop, const StorageSet &params,
                StorageSet non_restrict, StorageSet global_storages)
      : state_(stored_in_loop), params_(params),
        non_restrict_(std::move(non_restrict)),
        global_storages_(std::move(global_storages)) {}

  AccessCollection Run(const Stmt &body) {
    (*this)(body);
    for (const AccessSite &site : collection_.sites) {
      if (non_restrict_.count(site.storage) > 0) {
        collection_.unmodeled_storages.insert(site.storage);
      }
    }
    for (AccessSite &site : collection_.sites) {
      ComputeFootprint(&site);
    }
    return std::move(collection_);
  }

private:
  // ---- loops, launch dimensions and blocks --------------------------------

  void VisitStmt_(const ForNode *op) final {
    For loop = GetRef<For>(op);
    LoopFrame frame;
    frame.node = loop;
    frame.var = op->loop_var;
    frame.min = op->min;
    frame.extent = op->extent;
    frame.step = op->step;
    frames_.push_back(frame);
    state_.PushLoop(loop);
    ConstrVisitor::VisitStmt_(op);
    state_.LeaveLoop(loop);
    frames_.pop_back();
  }

  void VisitStmt_(const WhileNode *op) final {
    While loop = GetRef<While>(op);
    LoopFrame frame;
    frame.node = loop;
    frame.is_while = true;
    frames_.push_back(frame);
    state_.PushLoop(loop);
    ConstrVisitor::VisitStmt_(op);
    state_.LeaveLoop(loop);
    frames_.pop_back();
  }

  void VisitStmt_(const AttrStmtNode *op) final {
    // T.Kernel's launch dimensions reach this pass as thread_extent nodes.
    const bool is_block = op->attr_key == tirx::attr::thread_extent;
    if (is_block) {
      IterVar iv = Downcast<IterVar>(op->node);
      BlockFrame frame{iv->var, op->value, iv->thread_tag == "cthread"};
      block_frames_.push_back(frame);
    }
    ConstrVisitor::VisitStmt_(op);
    if (is_block) {
      block_frames_.pop_back();
    }
  }

  void VisitStmt_(const SBlockRealizeNode *op) final {
    // A realized block binds its iteration variables to outer expressions.
    std::vector<Var> bound;
    for (size_t i = 0; i < op->iter_values.size(); ++i) {
      if (i < op->block->iter_vars.size()) {
        Var var = op->block->iter_vars[i]->var;
        block_binds_[var] = op->iter_values[i];
        bound.push_back(var);
      }
    }
    ConstrVisitor::VisitStmt_(op);
    for (const Var &var : bound) {
      block_binds_.erase(var);
    }
  }

  void VisitStmt_(const SBlockNode *op) final {
    if (op->name_hint == "SIMT_VF" || op->name_hint == "SIMD_VF") {
      // A vector region executes per thread, so scalar writes are not
      // sequential state. Keep every GM access as an opaque alias even though
      // its precise per-thread execution domain is outside this analysis. In
      // particular, skipping the subtree must not make a neighbouring DMA load
      // look like a one-pass stream.
      PostOrderVisit(op->body, [&](const ObjectRef &node) {
        if (const auto *var = node.as<VarNode>()) {
          const Var handle = GetRef<Var>(var);
          if (handle.dtype().is_handle() && global_storages_.count(handle) > 0) {
            collection_.unmodeled_storages.insert(handle);
          }
        }
        if (const auto *load = node.as<BufferLoadNode>()) {
          if (IsGlobalBuffer(load->buffer)) {
            RecordScalarSite(load->buffer, /*is_load=*/true,
                             "GM access inside a per-thread vector region");
          }
        }
        const auto *store = node.as<BufferStoreNode>();
        if (store == nullptr) {
          return;
        }
        if (IsGlobalBuffer(store->buffer)) {
          RecordScalarSite(store->buffer, /*is_load=*/false,
                           "GM access inside a per-thread vector region");
        }
        if (IsScalarBuffer(store->buffer)) {
          state_.Invalidate(store->buffer->data);
        }
      });
      return;
    }
    ConstrVisitor::VisitStmt_(op);
  }

  // ---- control flow and scalar state --------------------------------------

  void VisitStmt_(const IfThenElseNode *op) final {
    const ScalarMap before = state_.Save();
    const bool atomic_before = atomic_armed_;
    const std::optional<PrimExpr> resolved_cond = ResolveIndex(op->condition);
    ConstrVisitor::VisitExpr(op->condition);
    ScalarMap then_state;
    bool atomic_then = atomic_before;
    {
      auto guard = MakeGuard(op->condition);
      conditions_.push_back(op->condition);
      ++conditional_depth_;
      ConstrVisitor::VisitStmt(op->then_case);
      --conditional_depth_;
      conditions_.pop_back();
      then_state = state_.Save();
      atomic_then = atomic_armed_;
    }
    // The else branch runs with the state on entry. Leaving the then branch's
    // writes in place would resolve its indices with them and would make the
    // merge see both branches as having written the same value.
    state_.Restore(before);
    atomic_armed_ = atomic_before;
    ScalarMap else_state = before;
    bool atomic_else = atomic_before;
    if (op->else_case) {
      auto guard = MakeGuard(Not(op->condition));
      conditions_.push_back(Not(op->condition));
      ++conditional_depth_;
      ConstrVisitor::VisitStmt(op->else_case.value());
      --conditional_depth_;
      conditions_.pop_back();
      else_state = state_.Save();
      atomic_else = atomic_armed_;
    }
    state_.MergeBranches(before, then_state, else_state, resolved_cond);
    // An atomic mode armed on either path stays armed: the merged state must
    // never classify a later store as a plain store.
    atomic_armed_ = atomic_then || atomic_else;
  }

  void VisitStmt_(const BufferStoreNode *op) final {
    const bool is_scalar = IsScalarBuffer(op->buffer);
    std::optional<PrimExpr> resolved;
    if (is_scalar) {
      resolved = ResolveIndex(op->value);
    }
    ConstrVisitor::VisitStmt_(op);
    if (IsGlobalBuffer(op->buffer)) {
      RecordScalarSite(op->buffer, /*is_load=*/false, "scalar GM store");
    }
    if (is_scalar) {
      state_.Store(op->buffer->data, resolved);
    }
  }

  void VisitExpr_(const BufferLoadNode *op) final {
    if (IsGlobalBuffer(op->buffer)) {
      RecordScalarSite(op->buffer, /*is_load=*/true, "scalar GM load");
    }
    ConstrVisitor::VisitExpr_(op);
  }

  void VisitExpr_(const VarNode *op) final {
    const Var var = GetRef<Var>(op);
    if (var.dtype().is_handle() && global_storages_.count(var) > 0) {
      // A raw GM pointer can be advanced or reinterpreted by an extern call;
      // structured accesses elsewhere in the kernel must not hide that escape.
      collection_.unmodeled_storages.insert(var);
    }
    ConstrVisitor::VisitExpr_(op);
  }

  /*! \brief \p expr with trusted scalar state and bind definitions inlined,
   *         or unset when it reads state that cannot be resolved. */
  std::optional<PrimExpr> ResolveIndex(const PrimExpr &expr) {
    return IndexResolver::Resolve(expr, state_, block_binds_, constr_stack_,
                                  params_, &collection_.unmodeled_storages);
  }

  // ---- copies ---------------------------------------------------------------

  void VisitExpr_(const CallNode *op) final {
    if (IsAscendCopyCall(op)) {
      VisitCopyCall(op);
      return;
    }
    if (op->op.same_as(ascend_set_atomic())) {
      atomic_armed_ = true;
    } else if (op->op.same_as(ascend_set_atomic_none())) {
      atomic_armed_ = false;
    }
    ConstrVisitor::VisitExpr_(op);
  }

  void VisitCopyCall(const CallNode *op) {
    AscendCopy copy(op->args, op->annotations);
    // Visit the region expressions rather than the region loads, so the GM
    // operand of the copy is not taken for a scalar access while a scalar
    // read feeding an index still is.
    for (const Array<Range> &ranges : {copy->src_range, copy->dst_range}) {
      for (const Range &range : ranges) {
        ConstrVisitor::VisitExpr(range->min);
        ConstrVisitor::VisitExpr(range->extent);
      }
    }
    const DMAPath path = GetDMAPath(copy->src, copy->dst);
    if (path == DMAPath::kNone) {
      return;
    }
    const bool gm_is_src =
        path == DMAPath::kGMToUB || path == DMAPath::kGMToL1;

    AccessSite site;
    site.call = GetRef<Call>(op);
    site.buffer = gm_is_src ? copy->src : copy->dst;
    site.storage = site.buffer->data;
    site.path = ToAccessPath(path);
    site.operation = gm_is_src ? AccessOperation::kLoad
                               : (atomic_armed_ ? AccessOperation::kAtomic
                                                : AccessOperation::kStore);
    site.has_explicit_hint = copy->l2_cache_ctrl.defined();
    site.explicit_mode = copy->L2CacheCtrlOr(0);
    FillExecutionContext(&site);
    ResolveRegion(&site, gm_is_src ? copy->src_range : copy->dst_range);
    site.order = collection_.sites.size();
    collection_.sites.push_back(std::move(site));
  }

  /*! \brief Record a GM access this analysis cannot model as a DMA copy. */
  void RecordScalarSite(const Buffer &buffer, bool is_load,
                        const char *note) {
    AccessSite site;
    site.buffer = buffer;
    site.storage = buffer->data;
    site.path = AccessPath::kUnknown;
    site.operation = is_load ? AccessOperation::kLoad : AccessOperation::kStore;
    site.note = note;
    FillExecutionContext(&site);
    site.order = collection_.sites.size();
    collection_.sites.push_back(std::move(site));
  }

  /*! \brief Copy the loop, block and guard context of the current point. */
  void FillExecutionContext(AccessSite *site) {
    site->conditional = conditional_depth_ > 0;
    for (const PrimExpr &condition : conditions_) {
      const std::optional<PrimExpr> resolved = ResolveIndex(condition);
      if (!resolved.has_value()) {
        site->guards_resolved = false;
      } else {
        site->guards.push_back(resolved.value());
      }
    }
    for (const LoopFrame &frame : frames_) {
      site->in_while = site->in_while || frame.is_while;
      if (frame.var.defined()) {
        site->loop_vars.push_back(frame.var.value());
        site->loop_mins.push_back(frame.min.value());
        site->loop_extents.push_back(frame.extent.value());
        site->loop_steps.push_back(frame.step);
      }
      site->innermost_loop = frame.node;
    }
    const bool cube_path = site->path == AccessPath::kGMToL1 ||
                           site->path == AccessPath::kL0CToGM;
    for (const BlockFrame &frame : block_frames_) {
      if (frame.is_subcore && cube_path) {
        // GM->L1 and L0C->GM execute on the shared Cube side of a mixed
        // kernel, not once per AIV cthread. Treating sid as an independent
        // launch dimension would hide real streaming proofs.
        continue;
      }
      site->block_vars.push_back(frame.var);
      site->block_extents.push_back(frame.extent);
    }
    site->ctx = GetConstrSet();
  }

  /*! \brief Inline trusted state into the GM-side ranges of \p site. */
  void ResolveRegion(AccessSite *site, const Array<Range> &ranges) {
    std::vector<Range> resolved;
    resolved.reserve(ranges.size());
    for (const Range &range : ranges) {
      const std::optional<PrimExpr> min = ResolveIndex(range->min);
      const std::optional<PrimExpr> extent =
          min.has_value() ? ResolveIndex(range->extent) : std::nullopt;
      if (!min.has_value() || !extent.has_value()) {
        site->region = ranges;
        site->region_resolved = false;
        site->note = "index reads unresolved state";
        return;
      }
      resolved.push_back(Range::FromMinExtent(min.value(), extent.value()));
    }
    site->region = Array<Range>(resolved.begin(), resolved.end());
    site->region_resolved = true;
    ResolveStorageRange(site);
  }

  /*! \brief Compute a conservative physical hull for cross-view comparison. */
  void ResolveStorageRange(AccessSite *site) {
    const Buffer &buffer = site->buffer;
    arith::Analyzer ana;
    site->ctx.Populate(ana);
    if (!buffer->strides.empty()) {
      for (const PrimExpr &stride : buffer->strides) {
        const std::optional<PrimExpr> resolved = ResolveIndex(stride);
        if (!resolved.has_value() || !ana.CanProve(resolved.value() >= 0)) {
          return;
        }
      }
    }
    Array<PrimExpr> min_indices;
    Array<PrimExpr> max_indices;
    for (const Range &range : site->region) {
      if (!ana.CanProve(range->extent > 0)) {
        return;
      }
      min_indices.push_back(range->min);
      max_indices.push_back(range->min + range->extent - 1);
    }
    const Array<PrimExpr> min_offset = buffer->ElemOffset(min_indices);
    const Array<PrimExpr> max_offset = buffer->ElemOffset(max_indices);
    if (min_offset.size() != 1 || max_offset.size() != 1) {
      return;
    }
    const std::optional<PrimExpr> min = ResolveIndex(min_offset[0]);
    const std::optional<PrimExpr> max = ResolveIndex(max_offset[0]);
    if (!min.has_value() || !max.has_value()) {
      return;
    }
    const DataType bits_dtype = DataType::Int(64);
    const int64_t element_bits = static_cast<int64_t>(buffer->dtype.bits()) *
                                 buffer->dtype.lanes();
    const PrimExpr element_bits_expr = IntImm(bits_dtype, element_bits);
    site->storage_min_bit = cast(bits_dtype, min.value()) * element_bits_expr;
    site->storage_end_bit =
        (cast(bits_dtype, max.value()) + 1) * element_bits_expr;
    site->storage_range_resolved = true;
  }

  ScalarState state_;
  const StorageSet &params_;
  StorageSet non_restrict_;
  StorageSet global_storages_;
  std::vector<LoopFrame> frames_;
  std::vector<BlockFrame> block_frames_;
  VarMap block_binds_;
  size_t conditional_depth_ = 0;
  std::vector<PrimExpr> conditions_;
  bool atomic_armed_ = false;
  AccessCollection collection_;
};

// ============================================================================
// 6. Footprint
// ============================================================================

/*! \brief Period of a `loop_var % period == 0` guard, or -1. */
int64_t ModuloZeroPeriod(const PrimExpr &guard, const Var &loop_var) {
  const auto *eq = guard.as<EQNode>();
  if (eq == nullptr) {
    return -1;
  }
  PrimExpr modulo;
  if (const int64_t *value = as_const_int(eq->a);
      value != nullptr && *value == 0) {
    modulo = eq->b;
  } else if (const int64_t *value = as_const_int(eq->b);
             value != nullptr && *value == 0) {
    modulo = eq->a;
  } else {
    return -1;
  }
  PrimExpr dividend;
  PrimExpr divisor;
  if (const auto *op = modulo.as<FloorModNode>()) {
    dividend = op->a;
    divisor = op->b;
  } else if (const auto *op = modulo.as<ModNode>()) {
    dividend = op->a;
    divisor = op->b;
  } else {
    return -1;
  }
  const int64_t *period = as_const_int(divisor);
  return dividend.same_as(loop_var) && period != nullptr && *period > 0
             ? *period
             : -1;
}

/*! \brief Exact-domain divisors for every loop, or empty when unsupported. */
std::vector<int64_t> ConditionalDivisors(const AccessSite &site) {
  if (!site.conditional) {
    return std::vector<int64_t>(site.loop_vars.size(), 1);
  }
  if (!site.guards_resolved) {
    return {};
  }
  std::vector<int64_t> divisors(site.loop_vars.size(), 1);
  for (const PrimExpr &guard : site.guards) {
    bool matched = false;
    for (size_t i = 0; i < site.loop_vars.size(); ++i) {
      const int64_t period = ModuloZeroPeriod(guard, site.loop_vars[i]);
      if (period < 0) {
        continue;
      }
      const int64_t *min = as_const_int(site.loop_mins[i]);
      const int64_t *step = site.loop_steps[i].defined()
                                ? as_const_int(site.loop_steps[i].value())
                                : nullptr;
      if (min == nullptr || *min != 0 ||
          (site.loop_steps[i].defined() &&
           (step == nullptr || *step != 1)) ||
          (divisors[i] != 1 && divisors[i] != period)) {
        return {};
      }
      divisors[i] = period;
      matched = true;
      break;
    }
    if (!matched) {
      return {};
    }
  }
  return divisors;
}

/*!
 * \brief Lower bounds of the bytes \p site transfers.
 *
 * bytes_per_exec counts one execution, bytes_per_block one block over all of
 * its loop iterations, and footprint_bytes the whole launch. A guarded site
 * whose execution domain cannot be interpreted exactly has no launch bound.
 */
void ComputeFootprint(AccessSite *site) {
  arith::Analyzer ana;
  site->ctx.Populate(ana);
  int64_t elements = 1;
  for (const Range &range : site->region) {
    elements = SaturatingMul(elements, LowerBound(range->extent, &ana));
  }
  const int64_t elem_bits = std::max<int64_t>(site->buffer->dtype.bits(), 1) *
                            site->buffer->dtype.lanes();
  site->bytes_per_exec =
      elements < 0 ? -1 : SaturatingMul(elements, elem_bits) / 8;
  const std::vector<int64_t> divisors = ConditionalDivisors(*site);
  int64_t per_block = site->bytes_per_exec;
  for (size_t i = 0; i < site->loop_extents.size(); ++i) {
    int64_t trips = TripCountLowerBound(site->loop_extents[i],
                                        site->loop_steps[i], &ana);
    if (!divisors.empty() && divisors[i] > 1 && trips > 0) {
      // For min=0, step=1, this floor is a conservative lower bound of the
      // exact number of iterations satisfying loop_var % period == 0.
      trips /= divisors[i];
    }
    per_block = SaturatingMul(per_block, trips);
  }
  const bool unmodeled_guard = site->conditional && divisors.empty();
  site->bytes_per_block = unmodeled_guard ? -1 : per_block;
  int64_t total = per_block;
  for (const PrimExpr &extent : site->block_extents) {
    total = SaturatingMul(total, LowerBound(extent, &ana));
  }
  site->footprint_bytes = unmodeled_guard ? -1 : total;
  site->footprint_known = site->footprint_bytes >= 0;
  if (!site->footprint_known && site->note.empty()) {
    site->note = "footprint has no positive lower bound";
  }
}

} // namespace

const char *AccessOperationName(AccessOperation operation) {
  switch (operation) {
  case AccessOperation::kLoad:
    return "load";
  case AccessOperation::kStore:
    return "store";
  case AccessOperation::kAtomic:
    return "atomic";
  case AccessOperation::kOther:
    return "other";
  }
  return "other";
}

const char *AccessPathName(AccessPath path) {
  switch (path) {
  case AccessPath::kGMToUB:
    return "gm_to_ub";
  case AccessPath::kUBToGM:
    return "ub_to_gm";
  case AccessPath::kGMToL1:
    return "gm_to_l1";
  case AccessPath::kL0CToGM:
    return "l0c_to_gm";
  case AccessPath::kUnknown:
    return "unknown";
  }
  return "unknown";
}

AccessCollection AccessCollection::Collect(const PrimFunc &func) {
  StorageSet params;
  for (const Var &param : func->params) {
    params.insert(param);
  }
  StorageSet non_restrict;
  StorageSet global_storages;
  for (const auto &[var, buffer] : func->buffer_map) {
    if (IsGlobalBuffer(buffer)) {
      global_storages.insert(var);
    }
  }
  if (const auto vars =
          func->GetAttr<Array<Var>>(tl::attr::kNonRestrictParams)) {
    for (const Var &var : vars.value()) {
      non_restrict.insert(var);
    }
  }
  PostOrderVisit(func->body, [&](const ObjectRef &node) {
    if (const auto *load = node.as<BufferLoadNode>()) {
      if (IsGlobalBuffer(load->buffer)) {
        global_storages.insert(load->buffer->data);
      }
    }
    if (const auto *store = node.as<BufferStoreNode>()) {
      if (IsGlobalBuffer(store->buffer)) {
        global_storages.insert(store->buffer->data);
      }
    }
    const auto *block = node.as<SBlockNode>();
    if (block == nullptr) {
      return;
    }
    const auto it = block->annotations.find(tl::attr::kNonRestrictParams);
    if (it == block->annotations.end()) {
      return;
    }
    for (const Var &var : Downcast<Array<Var>>((*it).second)) {
      non_restrict.insert(var);
    }
  });
  const LoopStoreMap stored_in_loop =
      LoopCarriedStoreCollector::Collect(func->body);
  SiteCollector collector(stored_in_loop, params, std::move(non_restrict),
                          std::move(global_storages));
  return collector.Run(func->body);
}

} // namespace ascend
} // namespace tl
} // namespace tvm
