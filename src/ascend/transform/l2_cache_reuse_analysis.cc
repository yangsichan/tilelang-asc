/*!
 * \file tl/ascend/transform/l2_cache_reuse_analysis.cc
 * \brief Stage 2 of AutoL2Cache: prove or refute reuse of a GM access.
 *
 * The file answers three questions per site, in this order:
 *
 *   1. same site    do two iterations of the site touch the same elements?
 *   2. across sites do two sites of one storage touch the same elements?
 *   3. across blocks do two blocks of one site touch the same elements?
 *
 * Every answer is a region comparison that is either proven by the analyzer
 * (or Z3), backed by a structural argument, or undecided. The verdict of a
 * site is derived from those answers, never from the absence of one: kNoReuse
 * requires a proof in every scope plus the absence of any unmodelled alias.
 */

#include "ascend/transform/l2_cache_reuse_analysis.h"

#include "ascend/transform/l2_cache_analysis_util.h"
#include "transform/common/int64_promoter.h"

#include <tvm/arith/analyzer.h>
#include <tvm/ir/cast.h>
#include <tvm/runtime/logging.h>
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
// 1. Region prover
// ============================================================================

constexpr unsigned kProverRLimit = 50000;
constexpr size_t kMaxProofQueries = 512;

/*! \brief Deterministic per-function bound on pairwise proof work. */
struct ProofBudget {
  size_t queries = 0;
  bool exhausted = false;
};

/*! \brief One proof attempt. No proof calls another, so a single query
 *         counter bounds the work of a function. */
struct ProofQuery {
  explicit ProofQuery(ProofBudget *budget) : budget(budget) {
    if (budget->queries >= kMaxProofQueries) {
      if (!budget->exhausted) {
        LOG(DEBUG) << "[AutoL2Cache] disjointness proof budget exhausted after "
                   << budget->queries
                   << " queries; the remaining pairs stay undecided";
      }
      budget->exhausted = true;
      return;
    }
    ++budget->queries;
    entered = true;
  }

  ProofBudget *budget;
  bool entered = false;
};

/*!
 * \brief Try to prove that two region instances never share an element.
 *
 * Modeled on RegionsMayConflict in auto_schedule/dependency_analysis.cc: both
 * constraint sets are replayed in one analyzer, and only a proof counts.
 *
 * \param a_sub Rename of the first instance's variables, empty to share every
 *        variable with the second instance.
 * \param b_sub Rename of the second instance's variables.
 * \param differ Variables known to differ between the two instances.
 */
bool ProveRegionsDisjoint(const Array<Range> &a, const ConstrSet &a_ctx,
                          const Map<Var, PrimExpr> &a_sub,
                          const Array<Range> &b, const ConstrSet &b_ctx,
                          const Map<Var, PrimExpr> &b_sub,
                          const std::vector<Var> &differ, ProofBudget *budget) {
  ProofQuery query(budget);
  if (!query.entered || a.size() != b.size() || a.empty()) {
    return false;
  }
  Map<Var, PrimExpr> a_rename = a_sub;
  Map<Var, PrimExpr> b_rename = b_sub;
  arith::Analyzer ana;
  ana.z3_prover.SetRLimit(kProverRLimit);
  ConstrSet a_local =
      a_rename.empty() ? a_ctx : a_ctx.RenameFrom("_l2a", a_rename);
  ConstrSet b_local =
      b_rename.empty() ? b_ctx : b_ctx.RenameFrom("_l2b", b_rename);
  ConstrSet instance_ctx;
  if (!differ.empty()) {
    PrimExpr different = Bool(false);
    for (const Var &var : differ) {
      different =
          different || (Substitute(var, a_rename) != Substitute(var, b_rename));
    }
    instance_ctx.AddConstr(different);
  }
  instance_ctx.Merge(a_local).Merge(b_local).Populate(ana);

  Int64Promoter promoter;
  // Widen before forming endpoints: casting a whole int32 expression hides
  // min/max tail bounds from the arithmetic simplifier.
  auto widen = [&promoter](const PrimExpr &expr,
                           const Map<Var, PrimExpr> &subs) {
    return cast(DataType::Int(64), promoter(Substitute(expr, subs)));
  };
  PrimExpr any_dim_disjoint = Bool(false);
  for (size_t i = 0; i < a.size(); ++i) {
    PrimExpr a_min = widen(a[i]->min, a_rename);
    PrimExpr a_extent = widen(a[i]->extent, a_rename);
    PrimExpr b_min = widen(b[i]->min, b_rename);
    PrimExpr b_extent = widen(b[i]->extent, b_rename);
    any_dim_disjoint = any_dim_disjoint || (a_extent <= 0) || (b_extent <= 0) ||
                       (a_min + a_extent <= b_min) ||
                       (b_min + b_extent <= a_min);
  }
  any_dim_disjoint = ana.Simplify(any_dim_disjoint);
  if (HasFloatNode(any_dim_disjoint) || HasFloatNode(a_local) ||
      HasFloatNode(b_local) || HasFloatNode(instance_ctx)) {
    // Z3 creates integer atoms for opaque expressions, and asking it to bound
    // a floating-point atom is fatal. Analyzer::CanProve falls back to Z3 on
    // its own, so a float anywhere means no proof attempt at all.
    return false;
  }
  // One query: CanProve already ends in z3_prover.CanProve.
  return ana.CanProve(any_dim_disjoint);
}

/*! \brief Rename every variable of \p vars on both sides of a proof. */
void RenameBothSides(const std::vector<Var> &vars, Map<Var, PrimExpr> *a_sub,
                     Map<Var, PrimExpr> *b_sub) {
  for (const Var &var : vars) {
    if (!a_sub->count(var)) {
      a_sub->Set(var, var.copy_with_suffix("_l2a"));
      b_sub->Set(var, var.copy_with_suffix("_l2b"));
    }
  }
}

/*!
 * \brief Try to prove that two executions of \p site that differ in \p differ
 *        touch disjoint elements. The other instance variables are free.
 */
bool ProveSelfDisjoint(const AccessSite &site, const std::vector<Var> &differ,
                       ProofBudget *budget) {
  Map<Var, PrimExpr> a_sub, b_sub;
  RenameBothSides(site.loop_vars, &a_sub, &b_sub);
  RenameBothSides(site.block_vars, &a_sub, &b_sub);
  return ProveRegionsDisjoint(site.region, site.ctx, a_sub, site.region,
                              site.ctx, b_sub, differ, budget);
}

/*! \brief The regions two sites are compared by: index space for one Buffer,
 *         physical hull for two views of one storage. */
bool ComparisonRegions(const AccessSite &a, const AccessSite &b,
                       Array<Range> *a_region, Array<Range> *b_region) {
  if (a.buffer.same_as(b.buffer)) {
    *a_region = a.region;
    *b_region = b.region;
    return true;
  }
  // Different views have different index spaces. Compare their physical
  // bounding intervals instead. Bounding boxes may introduce false overlap,
  // but disjoint boxes are a sound proof for every contained access.
  if (!a.storage_range_resolved || !b.storage_range_resolved) {
    return false;
  }
  *a_region = {Range::FromMinExtent(a.storage_min_bit,
                                    a.storage_end_bit - a.storage_min_bit)};
  *b_region = {Range::FromMinExtent(b.storage_min_bit,
                                    b.storage_end_bit - b.storage_min_bit)};
  return true;
}

/*!
 * \brief Try to prove that \p a and \p b touch disjoint elements in every
 *        pair of executions.
 *
 * Both sites are instantiated as independent executions, so every instance
 * variable is renamed per side. The pairs are not required to differ: two
 * sites of the same iteration read the same bytes when their regions agree,
 * which is the most common kind of reuse. Requiring a difference would hide
 * exactly those pairs and let a load that is read twice pass as one-pass.
 */
bool ProveSitesDisjoint(const AccessSite &a, const AccessSite &b,
                        ProofBudget *budget) {
  if (!a.storage.same_as(b.storage) ||
      a.operation == AccessOperation::kAtomic ||
      b.operation == AccessOperation::kAtomic || !a.region_resolved ||
      !b.region_resolved) {
    return false;
  }
  Array<Range> a_region, b_region;
  if (!ComparisonRegions(a, b, &a_region, &b_region)) {
    return false;
  }
  Map<Var, PrimExpr> a_sub, b_sub;
  RenameBothSides(a.loop_vars, &a_sub, &b_sub);
  RenameBothSides(a.block_vars, &a_sub, &b_sub);
  RenameBothSides(b.loop_vars, &a_sub, &b_sub);
  RenameBothSides(b.block_vars, &a_sub, &b_sub);
  return ProveRegionsDisjoint(a_region, a.ctx, a_sub, b_region, b.ctx, b_sub,
                              {}, budget);
}

// ============================================================================
// 2. Across-site relation
// ============================================================================

/*!
 * \brief Whether distinct elements of \p site can share one physical byte.
 *
 * Element-wise disjointness is not byte-wise one-pass behaviour for a packed
 * sub-byte dtype, so no disjointness conclusion may be trusted for it.
 */
bool IsSubByte(const AccessSite &site) {
  return site.buffer->dtype.bits() * site.buffer->dtype.lanes() < 8;
}
/*! \brief The relation of two sites of one storage, with its evidence. */
struct PairRelation {
  RegionRelation relation = RegionRelation::kUnknown;
  EvidenceLevel level = EvidenceLevel::kUnknown;
  std::string detail;
};

/*!
 * \brief Whether pairing the i-th execution of \p a with the i-th execution of
 *        \p b is a valid witness.
 *
 * Both sites must iterate over the same instance variables with the same
 * ranges, must execute unconditionally, and must actually run at least once.
 * The substitutions map both sides onto shared variables so that the regions
 * can be compared in one analyzer.
 */
bool CorrespondingIterations(const AccessSite &a, const AccessSite &b,
                             Map<Var, PrimExpr> *a_sub,
                             Map<Var, PrimExpr> *b_sub) {
  if (a.conditional || b.conditional || a.in_while || b.in_while ||
      !a.region_resolved || !b.region_resolved ||
      a.loop_vars.size() != b.loop_vars.size() ||
      a.block_vars.size() != b.block_vars.size()) {
    return false;
  }
  for (size_t i = 0; i < a.loop_vars.size(); ++i) {
    Var common("l2_reuse_loop_" + std::to_string(i), a.loop_vars[i].dtype());
    a_sub->Set(a.loop_vars[i], common);
    b_sub->Set(b.loop_vars[i], common);
  }
  for (size_t i = 0; i < a.block_vars.size(); ++i) {
    Var common("l2_reuse_block_" + std::to_string(i), a.block_vars[i].dtype());
    a_sub->Set(a.block_vars[i], common);
    b_sub->Set(b.block_vars[i], common);
  }
  auto equal_after_substitution = [&](const PrimExpr &a_expr,
                                      const PrimExpr &b_expr) {
    return ExprDeepEqual()(Substitute(a_expr, *a_sub),
                           Substitute(b_expr, *b_sub));
  };
  arith::Analyzer ana;
  a.ctx.Populate(ana);
  for (size_t i = 0; i < a.loop_vars.size(); ++i) {
    if (!equal_after_substitution(a.loop_mins[i], b.loop_mins[i]) ||
        !equal_after_substitution(a.loop_extents[i], b.loop_extents[i]) ||
        a.loop_steps[i].defined() != b.loop_steps[i].defined() ||
        LowerBound(a.loop_extents[i], &ana) <= 0) {
      return false;
    }
    if (a.loop_steps[i].defined() &&
        !equal_after_substitution(a.loop_steps[i].value(),
                                  b.loop_steps[i].value())) {
      return false;
    }
  }
  for (size_t i = 0; i < a.block_vars.size(); ++i) {
    if (!equal_after_substitution(a.block_extents[i], b.block_extents[i]) ||
        LowerBound(a.block_extents[i], &ana) <= 0) {
      return false;
    }
  }
  return true;
}

/*!
 * \brief Classify the relation of two regions in corresponding iterations.
 *
 * Only proofs count: the regions are identical, one contains the other, or
 * they provably share at least one element. Anything else stays undecided.
 */
PairRelation ClassifyCorrespondingRegions(const AccessSite &a,
                                          const AccessSite &b,
                                          const Map<Var, PrimExpr> &a_sub,
                                          const Map<Var, PrimExpr> &b_sub) {
  PairRelation result;
  Array<Range> a_region, b_region;
  if (!ComparisonRegions(a, b, &a_region, &b_region) ||
      a_region.size() != b_region.size() || a_region.empty()) {
    result.detail = "regions cannot be compared";
    return result;
  }
  arith::Analyzer ana;
  // RenameFrom takes its substitution map by mutable reference, so both sides
  // get a local copy the caller keeps untouched.
  Map<Var, PrimExpr> a_rename = a_sub;
  Map<Var, PrimExpr> b_rename = b_sub;
  ConstrSet ctx = a.ctx.RenameFrom("_l2a", a_rename)
                      .Merge(b.ctx.RenameFrom("_l2b", b_rename));
  ctx.Populate(ana);

  bool identical = true;
  bool a_contains_b = true;
  bool b_contains_a = true;
  bool intersects = true;
  for (size_t i = 0; i < a_region.size(); ++i) {
    const PrimExpr a_min = Substitute(a_region[i]->min, a_sub);
    const PrimExpr a_extent = Substitute(a_region[i]->extent, a_sub);
    const PrimExpr b_min = Substitute(b_region[i]->min, b_sub);
    const PrimExpr b_extent = Substitute(b_region[i]->extent, b_sub);
    identical = identical && ExprDeepEqual()(a_min, b_min) &&
                ExprDeepEqual()(a_extent, b_extent);
    a_contains_b = a_contains_b && ana.CanProve(b_extent > 0) &&
                   ana.CanProve(a_min <= b_min) &&
                   ana.CanProve(b_min + b_extent <= a_min + a_extent);
    b_contains_a = b_contains_a && ana.CanProve(a_extent > 0) &&
                   ana.CanProve(b_min <= a_min) &&
                   ana.CanProve(a_min + a_extent <= b_min + b_extent);
    intersects = intersects && ana.CanProve(a_extent > 0) &&
                 ana.CanProve(b_extent > 0) &&
                 ana.CanProve(a_min < b_min + b_extent) &&
                 ana.CanProve(b_min < a_min + a_extent);
  }
  if (identical) {
    result.relation = RegionRelation::kIdentical;
    result.level = EvidenceLevel::kProven;
    result.detail = "both sites read the same region";
    return result;
  }
  if (a_contains_b || b_contains_a) {
    result.relation = RegionRelation::kContains;
    result.level = EvidenceLevel::kProven;
    result.detail = a_contains_b ? "this site contains the other site's region"
                                 : "the other site's region contains this one";
    return result;
  }
  if (intersects) {
    result.relation = RegionRelation::kOverlaps;
    result.level = EvidenceLevel::kProven;
    result.detail = "both sites provably read common elements";
    return result;
  }
  result.detail = "the regions may or may not share elements";
  return result;
}

bool IsPositive(RegionRelation relation);

/*! \brief The relation of two sites of one storage. */
PairRelation CompareSites(const AccessSite &a, const AccessSite &b,
                          ProofBudget *budget) {
  PairRelation result;
  if (!a.storage.same_as(b.storage)) {
    result.detail = "different storage";
    return result;
  }
  if (a.operation == AccessOperation::kAtomic ||
      b.operation == AccessOperation::kAtomic) {
    result.detail = "an atomic access has no modelled ordering";
    return result;
  }
  if (!a.region_resolved || !b.region_resolved) {
    result.detail = "a region is unresolved";
    return result;
  }
  if (IsSubByte(a) || IsSubByte(b)) {
    result.detail = "sub-byte elements may share a physical byte";
    return result;
  }
  // The lockstep classification needs no Z3 query, and a proven positive
  // relation already rules out disjointness, so it runs first.
  PairRelation lockstep;
  bool have_lockstep = false;
  if (a.operation == AccessOperation::kLoad &&
      b.operation == AccessOperation::kLoad) {
    Map<Var, PrimExpr> a_sub, b_sub;
    if (CorrespondingIterations(a, b, &a_sub, &b_sub)) {
      lockstep = ClassifyCorrespondingRegions(a, b, a_sub, b_sub);
      have_lockstep = true;
      if (IsPositive(lockstep.relation)) {
        return lockstep;
      }
    }
  }
  if (ProveSitesDisjoint(a, b, budget)) {
    result.relation = RegionRelation::kDisjoint;
    result.level = EvidenceLevel::kProven;
    result.detail = "no execution pair shares an element";
    return result;
  }
  if (budget->exhausted) {
    result.detail = "disjointness proof budget exhausted";
    return result;
  }
  // Only two reads can reuse each other's cached lines. A store that a load
  // may read back is handled by the disjointness requirement above, never as
  // read reuse.
  if (a.operation != AccessOperation::kLoad ||
      b.operation != AccessOperation::kLoad) {
    result.detail = "a non-load site cannot prove read reuse";
    return result;
  }
  if (!have_lockstep) {
    result.detail = "the two sites do not iterate in lockstep";
    return result;
  }
  return lockstep;
}

// ============================================================================
// 3. Same-site and across-block relations
// ============================================================================

/*!
 * \brief Exact trip count of a loop with a constant extent and step.
 *
 * A lower bound of one proves that the loop runs, not that it runs once, so
 * "this loop cannot repeat" needs the exact count.
 */
std::optional<int64_t> ExactTripCount(const PrimExpr &extent,
                                      const Optional<PrimExpr> &step) {
  const int64_t *size = as_const_int(extent);
  if (size == nullptr || *size < 0) {
    return std::nullopt;
  }
  int64_t stride = 1;
  if (step.defined()) {
    const int64_t *value = as_const_int(step.value());
    if (value == nullptr || *value <= 0) {
      return std::nullopt;
    }
    stride = *value;
  }
  return (*size + stride - 1) / stride;
}
/*! \brief Whether \p relation says the two regions share elements. */
bool IsPositive(RegionRelation relation) {
  return relation == RegionRelation::kIdentical ||
         relation == RegionRelation::kContains ||
         relation == RegionRelation::kOverlaps;
}

/*! \brief The relation between two iterations of one site. */
Conclusion AnalyzeSameSite(const AccessSite &site, ProofBudget *budget) {
  Conclusion conclusion;
  conclusion.kind = ConclusionKind::kSameSite;
  conclusion.relation = RegionRelation::kUnknown;
  if (site.in_while) {
    conclusion.detail = "inside a while loop";
    return conclusion;
  }
  if (site.loop_vars.empty()) {
    conclusion.relation = RegionRelation::kDisjoint;
    conclusion.level = EvidenceLevel::kProven;
    conclusion.detail = "the site executes once per block";
    return conclusion;
  }
  if (!site.region_resolved) {
    conclusion.detail = "the region is unresolved";
    return conclusion;
  }
  if (IsSubByte(site)) {
    conclusion.detail = "sub-byte elements may share a physical byte";
    return conclusion;
  }
  arith::Analyzer ana;
  site.ctx.Populate(ana);
  if (RegionIndependentOf(site.region, site.loop_vars)) {
    bool runs_twice = false;
    bool trip_unknown = false;
    for (size_t i = 0; i < site.loop_extents.size(); ++i) {
      // A lower bound of two proves that the loop repeats. A lower bound of
      // one only proves that it runs, so "at most once" needs the exact count.
      if (TripCountLowerBound(site.loop_extents[i], site.loop_steps[i], &ana) >=
          2) {
        runs_twice = true;
        continue;
      }
      const std::optional<int64_t> exact =
          ExactTripCount(site.loop_extents[i], site.loop_steps[i]);
      if (!exact.has_value() || exact.value() > 1) {
        trip_unknown = true;
      }
    }
    conclusion.relation = RegionRelation::kIdentical;
    if (runs_twice && !site.conditional) {
      conclusion.level = EvidenceLevel::kProven;
      conclusion.detail = "the region does not depend on the loop and the "
                          "loop runs more than once";
    } else if (runs_twice || trip_unknown) {
      conclusion.level = EvidenceLevel::kLikely;
      conclusion.detail = runs_twice
                              ? "the region does not depend on the loop, but "
                                "the access is conditional"
                              : "the region does not depend on the loop but "
                                "the trip count is unknown";
    } else {
      conclusion.relation = RegionRelation::kDisjoint;
      conclusion.level = EvidenceLevel::kProven;
      conclusion.detail = "every enclosing loop runs at most once";
    }
    return conclusion;
  }
  // A loop the region does not read repeats the very same region: two
  // executions that differ only in that loop read the same bytes, as long as
  // every enclosing loop runs at least once so that both executions exist.
  bool every_loop_runs = true;
  bool region_repeats = false;
  for (size_t i = 0; i < site.loop_vars.size(); ++i) {
    const int64_t trips =
        TripCountLowerBound(site.loop_extents[i], site.loop_steps[i], &ana);
    if (trips < 1) {
      every_loop_runs = false;
    }
    if (trips >= 2 && RegionIndependentOf(site.region, {site.loop_vars[i]})) {
      region_repeats = true;
    }
  }
  if (!site.conditional && every_loop_runs && region_repeats) {
    conclusion.relation = RegionRelation::kIdentical;
    conclusion.level = EvidenceLevel::kProven;
    conclusion.detail =
        "a loop the region does not read repeats the same region";
    return conclusion;
  }
  if (ProveSelfDisjoint(site, site.loop_vars, budget)) {
    conclusion.relation = RegionRelation::kDisjoint;
    conclusion.level = EvidenceLevel::kProven;
    conclusion.detail = "distinct iterations touch disjoint elements";
    return conclusion;
  }
  conclusion.detail = budget->exhausted
                          ? "disjointness proof budget exhausted"
                          : "distinct iterations may touch the same elements";
  return conclusion;
}

/*! \brief The relation between the executions of one site in two blocks. */
Conclusion AnalyzeAcrossBlocks(const AccessSite &site, ProofBudget *budget) {
  Conclusion conclusion;
  conclusion.kind = ConclusionKind::kAcrossBlock;
  conclusion.relation = RegionRelation::kUnknown;
  if (!site.region_resolved) {
    conclusion.detail = "the region is unresolved";
    return conclusion;
  }
  if (IsSubByte(site)) {
    conclusion.detail = "sub-byte elements may share a physical byte";
    return conclusion;
  }
  if (site.block_vars.empty()) {
    conclusion.relation = RegionRelation::kDisjoint;
    conclusion.level = EvidenceLevel::kProven;
    conclusion.detail = "the kernel launches a single block";
    return conclusion;
  }
  arith::Analyzer ana;
  site.ctx.Populate(ana);
  bool several_blocks = false;
  bool extent_unknown = false;
  for (const PrimExpr &extent : site.block_extents) {
    // As for loops, only an exact extent of one proves a single block.
    if (LowerBound(extent, &ana) >= 2) {
      several_blocks = true;
      continue;
    }
    const int64_t *exact = as_const_int(extent);
    if (exact == nullptr || *exact > 1) {
      extent_unknown = true;
    }
  }
  if (!several_blocks && !extent_unknown) {
    conclusion.relation = RegionRelation::kDisjoint;
    conclusion.level = EvidenceLevel::kProven;
    conclusion.detail = "only one block executes the access";
    return conclusion;
  }
  if (RegionIndependentOf(site.region, site.block_vars)) {
    conclusion.relation = RegionRelation::kIdentical;
    if (several_blocks && !site.conditional && !site.in_while) {
      conclusion.level = EvidenceLevel::kProven;
      conclusion.detail = "the region does not depend on the block and every "
                          "block executes the access";
    } else {
      conclusion.level = EvidenceLevel::kLikely;
      conclusion.detail = "the region does not depend on the block, but not "
                          "every block provably executes the access";
    }
    return conclusion;
  }
  if (ProveSelfDisjoint(site, site.block_vars, budget)) {
    conclusion.relation = RegionRelation::kDisjoint;
    conclusion.level = EvidenceLevel::kProven;
    conclusion.detail = "distinct blocks touch disjoint elements";
    return conclusion;
  }
  conclusion.detail = budget->exhausted
                          ? "disjointness proof budget exhausted"
                          : "distinct blocks may touch the same elements";
  return conclusion;
}

// ============================================================================
// 4. Verdict and retention interval
// ============================================================================

/*! \brief Scope bit a conclusion kind contributes. */
uint8_t ScopeOf(ConclusionKind kind) {
  switch (kind) {
  case ConclusionKind::kSameSite:
    return kSameSite;
  case ConclusionKind::kAcrossSite:
    return kAcrossSites;
  case ConclusionKind::kAcrossBlock:
    return kAcrossBlocks;
  case ConclusionKind::kRegionKnown:
  case ConclusionKind::kFootprintKnown:
  case ConclusionKind::kNoUnmodeledAlias:
    break;
  }
  return kNoScope;
}

/*!
 * \brief Derive the verdict of one site from its conclusions.
 *
 * kNoReuse is only reached when every scope that could read the data twice has
 * been proven disjoint and nothing outside the modelled sites can alias the
 * storage. A single undecided scope leaves the site kUnknown.
 */
void DeriveVerdict(SiteReuse *reuse) {
  bool positive_proven = false;
  bool positive_likely = false;
  uint8_t proven_scope = kNoScope;
  uint8_t likely_scope = kNoScope;
  bool region_known = false;
  bool no_alias = false;
  bool same_site_disjoint = false;
  bool block_disjoint = false;
  bool pairs_disjoint = true;
  for (const Conclusion &conclusion : reuse->conclusions) {
    switch (conclusion.kind) {
    case ConclusionKind::kRegionKnown:
      region_known = conclusion.level == EvidenceLevel::kProven;
      break;
    case ConclusionKind::kFootprintKnown:
      break;
    case ConclusionKind::kNoUnmodeledAlias:
      no_alias = conclusion.level == EvidenceLevel::kProven;
      break;
    case ConclusionKind::kSameSite:
    case ConclusionKind::kAcrossSite:
    case ConclusionKind::kAcrossBlock:
      if (IsPositive(conclusion.relation)) {
        if (conclusion.level == EvidenceLevel::kProven) {
          positive_proven = true;
          proven_scope |= ScopeOf(conclusion.kind);
        } else if (conclusion.level == EvidenceLevel::kLikely) {
          positive_likely = true;
          likely_scope |= ScopeOf(conclusion.kind);
        }
      } else if (conclusion.relation == RegionRelation::kDisjoint &&
                 conclusion.level == EvidenceLevel::kProven) {
        if (conclusion.kind == ConclusionKind::kSameSite) {
          same_site_disjoint = true;
        } else if (conclusion.kind == ConclusionKind::kAcrossBlock) {
          block_disjoint = true;
        }
      } else if (conclusion.kind == ConclusionKind::kAcrossSite) {
        pairs_disjoint = false;
      }
      break;
    }
  }
  if (positive_proven) {
    reuse->result = ReuseResult::kReuse;
    reuse->evidence = EvidenceLevel::kProven;
    reuse->scope = proven_scope;
    return;
  }
  if (positive_likely) {
    reuse->result = ReuseResult::kReuse;
    reuse->evidence = EvidenceLevel::kLikely;
    reuse->scope = likely_scope;
    return;
  }
  if (region_known && no_alias && same_site_disjoint && block_disjoint &&
      pairs_disjoint) {
    reuse->result = ReuseResult::kNoReuse;
    reuse->evidence = EvidenceLevel::kProven;
    reuse->scope = kNoScope;
    return;
  }
  reuse->result = ReuseResult::kUnknown;
  reuse->evidence = EvidenceLevel::kUnknown;
  reuse->scope = kNoScope;
}

/*!
 * \brief Bound the bytes that compete for L2 between two proven reads.
 *
 * The interval is per block: block identifiers are not an execution order, so
 * no launch-wide sum is used. Across two sites the competitors are the loads
 * ordered between them; across two iterations of one site they are the loads
 * of the same loop body.
 */
void ComputeRetentionIntervals(
    const AccessCollection &collection,
    const std::vector<std::pair<size_t, size_t>> &read_pairs,
    ReuseAnalysis *analysis) {
  const std::vector<AccessSite> &sites = collection.sites;
  for (const auto &[i, j] : read_pairs) {
    const AccessSite &a = sites[i];
    const AccessSite &b = sites[j];
    const int64_t working_set = std::min(a.bytes_per_exec, b.bytes_per_exec);
    if (working_set < 0) {
      continue;
    }
    const size_t lo = std::min(a.order, b.order);
    const size_t hi = std::max(a.order, b.order);
    int64_t competing = 0;
    for (const AccessSite &middle : sites) {
      if (middle.order <= lo || middle.order >= hi ||
          middle.operation != AccessOperation::kLoad) {
        continue;
      }
      // A load in the same loop body competes once per iteration; only a load
      // outside that body puts its whole block traffic between the two reads.
      const bool same_loop = middle.innermost_loop.defined() &&
                             a.innermost_loop.defined() &&
                             middle.innermost_loop.same_as(a.innermost_loop);
      const int64_t bytes =
          same_loop ? middle.bytes_per_exec : middle.bytes_per_block;
      if (bytes > 0) {
        competing = SaturatingAdd(competing, bytes);
      }
    }
    const int64_t interval = SaturatingAdd(working_set, competing);
    if (interval < 0) {
      continue;
    }
    for (size_t index : {i, j}) {
      analysis->sites[index].retention_interval_bytes =
          std::max(analysis->sites[index].retention_interval_bytes, interval);
    }
  }
  for (size_t i = 0; i < sites.size(); ++i) {
    const AccessSite &site = sites[i];
    const SiteReuse &reuse = analysis->sites[i];
    if (reuse.result != ReuseResult::kReuse ||
        reuse.evidence != EvidenceLevel::kProven ||
        (reuse.scope & kSameSite) == 0 || site.bytes_per_exec < 0 ||
        !site.innermost_loop.defined()) {
      continue;
    }
    int64_t competing = 0;
    for (const AccessSite &other : sites) {
      // The site itself is the reused working set, not traffic between the
      // two reads, so it is not counted twice.
      if (&other == &site || other.operation != AccessOperation::kLoad ||
          other.bytes_per_exec <= 0 || !other.innermost_loop.defined() ||
          !other.innermost_loop.same_as(site.innermost_loop)) {
        continue;
      }
      competing = SaturatingAdd(competing, other.bytes_per_exec);
    }
    const int64_t interval = SaturatingAdd(site.bytes_per_exec, competing);
    if (interval < 0) {
      continue;
    }
    analysis->sites[i].retention_interval_bytes =
        std::max(analysis->sites[i].retention_interval_bytes, interval);
  }
}

} // namespace

const char *ReuseResultName(ReuseResult result) {
  switch (result) {
  case ReuseResult::kReuse:
    return "reuse";
  case ReuseResult::kNoReuse:
    return "no_reuse";
  case ReuseResult::kUnknown:
    return "unknown";
  }
  return "unknown";
}

const char *EvidenceLevelName(EvidenceLevel level) {
  switch (level) {
  case EvidenceLevel::kProven:
    return "proven";
  case EvidenceLevel::kLikely:
    return "likely";
  case EvidenceLevel::kUnknown:
    return "unknown";
  }
  return "unknown";
}

const char *RegionRelationName(RegionRelation relation) {
  switch (relation) {
  case RegionRelation::kNotApplicable:
    return "n/a";
  case RegionRelation::kIdentical:
    return "identical";
  case RegionRelation::kContains:
    return "contains";
  case RegionRelation::kOverlaps:
    return "overlaps";
  case RegionRelation::kDisjoint:
    return "disjoint";
  case RegionRelation::kUnknown:
    return "unknown";
  }
  return "unknown";
}

const char *ConclusionKindName(ConclusionKind kind) {
  switch (kind) {
  case ConclusionKind::kRegionKnown:
    return "region_known";
  case ConclusionKind::kFootprintKnown:
    return "footprint_known";
  case ConclusionKind::kNoUnmodeledAlias:
    return "no_unmodeled_alias";
  case ConclusionKind::kSameSite:
    return "same_site";
  case ConclusionKind::kAcrossSite:
    return "across_site";
  case ConclusionKind::kAcrossBlock:
    return "across_block";
  }
  return "unknown";
}

ReuseAnalysis ReuseAnalysis::Analyze(const AccessCollection &collection) {
  ReuseAnalysis analysis;
  const std::vector<AccessSite> &sites = collection.sites;
  analysis.sites.resize(sites.size());
  ProofBudget budget;

  // ---- intrinsic conclusions ------------------------------------------------
  for (size_t i = 0; i < sites.size(); ++i) {
    const AccessSite &site = sites[i];
    SiteReuse &reuse = analysis.sites[i];

    Conclusion region;
    region.kind = ConclusionKind::kRegionKnown;
    region.level =
        site.region_resolved ? EvidenceLevel::kProven : EvidenceLevel::kUnknown;
    region.detail =
        site.region_resolved
            ? "the access region is resolved"
            : (site.note.empty() ? "the region is unresolved" : site.note);
    reuse.conclusions.push_back(std::move(region));

    Conclusion footprint;
    footprint.kind = ConclusionKind::kFootprintKnown;
    footprint.level =
        site.footprint_known ? EvidenceLevel::kProven : EvidenceLevel::kUnknown;
    footprint.detail = site.footprint_known
                           ? "a positive byte lower bound is known"
                           : "no positive byte lower bound is known";
    reuse.conclusions.push_back(std::move(footprint));

    Conclusion alias;
    alias.kind = ConclusionKind::kNoUnmodeledAlias;
    const bool aliased = collection.unmodeled_storages.count(site.storage) > 0;
    alias.level = aliased ? EvidenceLevel::kUnknown : EvidenceLevel::kProven;
    alias.detail = aliased
                       ? "the storage is also accessed outside the modelled "
                         "sites"
                       : "no access outside the modelled sites touches this "
                         "storage";
    reuse.conclusions.push_back(std::move(alias));

    reuse.conclusions.push_back(AnalyzeSameSite(site, &budget));
    reuse.conclusions.push_back(AnalyzeAcrossBlocks(site, &budget));
  }

  // ---- pairwise conclusions -------------------------------------------------
  std::unordered_map<Var, std::vector<size_t>, ObjectPtrHash, ObjectPtrEqual>
      by_storage;
  for (size_t i = 0; i < sites.size(); ++i) {
    by_storage[sites[i].storage].push_back(i);
  }
  std::vector<std::pair<size_t, size_t>> read_pairs;
  for (const auto &[storage, indices] : by_storage) {
    for (size_t x = 0; x < indices.size(); ++x) {
      for (size_t y = x + 1; y < indices.size(); ++y) {
        const size_t i = indices[x];
        const size_t j = indices[y];
        PairRelation relation = CompareSites(sites[i], sites[j], &budget);
        const bool positive = IsPositive(relation.relation);
        for (size_t index : {i, j}) {
          Conclusion conclusion;
          conclusion.kind = ConclusionKind::kAcrossSite;
          conclusion.relation = relation.relation;
          conclusion.level = relation.level;
          conclusion.other_site = static_cast<int64_t>(index == i ? j : i);
          conclusion.detail = relation.detail;
          analysis.sites[index].conclusions.push_back(std::move(conclusion));
        }
        if (!positive || relation.level != EvidenceLevel::kProven) {
          continue;
        }
        read_pairs.emplace_back(i, j);
      }
    }
  }

  // The verdict comes first: the same-site retention interval reads the reuse
  // result, and computing it before the verdict left that branch dead.
  for (SiteReuse &reuse : analysis.sites) {
    DeriveVerdict(&reuse);
  }
  ComputeRetentionIntervals(collection, read_pairs, &analysis);
  analysis.proof_queries = budget.queries;
  analysis.proof_budget_exhausted = budget.exhausted;
  return analysis;
}

} // namespace ascend
} // namespace tl
} // namespace tvm
