/*!
 * \file tl/ascend/transform/l2_cache_reuse_analysis.h
 * \brief Stage 2 of AutoL2Cache: does this GM access read the same bytes twice?
 *
 * The stage consumes the normalized sites of l2_cache_access_analysis.h and
 * answers, per site, whether the data it reads can be read again, in which
 * scope, and how reliable that answer is. It never looks at a cache mode: the
 * verdict is a fact about the program, not a decision about the hardware.
 *
 * Three questions are asked, and only these three:
 *
 *   - same site, across iterations of its own loops;
 *   - across sites, for two accesses of the same storage;
 *   - across blocks, for one access every block performs.
 *
 * A negative answer is a proof, not the absence of a positive one. A site is
 * kNoReuse only when every scope that could reuse its bytes has been proven
 * disjoint and no unmodelled access can alias it.
 */

#ifndef TVM_TL_ASCEND_TRANSFORM_L2_CACHE_REUSE_ANALYSIS_H_
#define TVM_TL_ASCEND_TRANSFORM_L2_CACHE_REUSE_ANALYSIS_H_

#include "ascend/transform/l2_cache_access_analysis.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace tvm {
namespace tl {
namespace ascend {

/*! \brief Whether the analyzed data can be read more than once. */
enum class ReuseResult {
  kReuse,   /*!< an effective reuse was found */
  kNoReuse, /*!< proven: no reuse inside the modeled scope */
  kUnknown, /*!< neither proven nor refuted */
};

/*! \brief Where a reuse happens. Bit flags: several scopes can hold at once. */
enum ReuseScope : uint8_t {
  kNoScope = 0,
  kSameSite = 1 << 0,     /*!< one access site, across its own iterations */
  kAcrossSites = 1 << 1,  /*!< two different access sites */
  kAcrossBlocks = 1 << 2, /*!< two different blocks */
};

/*! \brief How reliable a conclusion is. */
enum class EvidenceLevel {
  kProven,  /*!< derived by region comparison or constraint solving */
  kLikely,  /*!< structural evidence that is not a complete proof */
  kUnknown, /*!< no reliable evidence */
};

/*! \brief Which question a conclusion answers. */
enum class ConclusionKind {
  kRegionKnown,      /*!< the access region is resolved */
  kFootprintKnown,   /*!< a positive byte lower bound is known */
  kNoUnmodeledAlias, /*!< nothing outside the modeled sites touches the storage
                      */
  kSameSite,         /*!< relation between two iterations of one site */
  kAcrossSite,       /*!< relation between two sites of one storage */
  kAcrossBlock,      /*!< relation between two blocks of one site */
};

/*! \brief Relation between the two regions a conclusion compares. */
enum class RegionRelation {
  kNotApplicable, /*!< the conclusion is not a region comparison */
  kIdentical,     /*!< the same elements */
  kContains,      /*!< one region contains the other */
  kOverlaps,      /*!< the regions share elements */
  kDisjoint,      /*!< the regions share no element */
  kUnknown,       /*!< the relation could not be decided */
};

const char *ReuseResultName(ReuseResult result);
const char *EvidenceLevelName(EvidenceLevel level);
const char *RegionRelationName(RegionRelation relation);
const char *ConclusionKindName(ConclusionKind kind);

/*! \brief One answered question about one site. */
struct Conclusion {
  ConclusionKind kind = ConclusionKind::kRegionKnown;
  RegionRelation relation = RegionRelation::kNotApplicable;
  EvidenceLevel level = EvidenceLevel::kUnknown;
  /*! \brief Index of the other site of a kAcrossSite conclusion, else -1. */
  int64_t other_site = -1;
  std::string detail;
};

/*! \brief Everything stage 2 knows about one site. */
struct SiteReuse {
  ReuseResult result = ReuseResult::kUnknown;
  uint8_t scope = kNoScope;
  EvidenceLevel evidence = EvidenceLevel::kUnknown;
  std::vector<Conclusion> conclusions;
  /*!
   * \brief Lower bound on the bytes that compete for L2 between two proven
   *        reads of this site's data: the reused working set plus the loads
   *        ordered between them. -1 when no such interval is proven.
   */
  int64_t retention_interval_bytes = -1;
};

/*! \brief Reuse verdicts of every site of one function. */
struct ReuseAnalysis {
  std::vector<SiteReuse> sites; /*!< parallel to AccessCollection::sites */

  size_t proof_queries = 0;
  bool proof_budget_exhausted = false;

  /*! \brief Analyze the reuse of every site of \p collection. */
  static ReuseAnalysis Analyze(const AccessCollection &collection);
};

} // namespace ascend
} // namespace tl
} // namespace tvm

#endif // TVM_TL_ASCEND_TRANSFORM_L2_CACHE_REUSE_ANALYSIS_H_
