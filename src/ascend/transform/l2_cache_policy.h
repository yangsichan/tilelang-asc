/*!
 * \file tl/ascend/transform/l2_cache_policy.h
 * \brief Stage 3 of AutoL2Cache: which hardware cache mode, and why.
 *
 * The policy is a pure function of an access summary. It never inspects IR,
 * so the decision table can be unit tested and its thresholds calibrated
 * without building a kernel. Access-pattern analysis lives in
 * l2_cache_access_analysis.h and l2_cache_reuse_analysis.h.
 *
 * Version one optimizes GM loads only, and only with two hardware modes:
 * NORMAL_LAST_VICTIM (1) for a proven reuse whose retention interval reaches
 * the L2 capacity, and NOTALLOC_KEEP (4) for a proven one-pass stream. Every
 * other verdict keeps the path default.
 */

#ifndef TVM_TL_ASCEND_TRANSFORM_L2_CACHE_POLICY_H_
#define TVM_TL_ASCEND_TRANSFORM_L2_CACHE_POLICY_H_

#include "ascend/transform/l2_cache_access_analysis.h"
#include "ascend/transform/l2_cache_reuse_analysis.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace tvm {
namespace tl {
namespace ascend {

/*! \brief dav-3510 c_api asc_load_l2_cache_mode::NORMAL_LAST_VICTIM. */
constexpr int kL2LoadNormalLastVictim = 1;

/*! \brief dav-3510 c_api asc_load_l2_cache_mode::NOTALLOC_KEEP. */
constexpr int kL2LoadNotallocKeep = 4;

/*! \brief Who decided the mode of a site. */
enum class DecisionSource {
  kExplicit, /*!< the user wrote l2_cache_ctrl */
  kAuto,     /*!< this policy selected a mode */
  kDefault,  /*!< the path default is kept */
};

/*! \brief Why a site received its verdict. */
enum class DecisionReason {
  kExplicitHintPreserved,
  kReuseDetected,
  kProvenStreaming,
  kUnknownAccess,
  kUnknownReuse,
  kInsufficientEvidence,
  kCachePressureNotMet,
  kUnsupportedPath,
  kOperationNotEligible,
  kNoBenefit,
};

const char *DecisionSourceName(DecisionSource source);
const char *DecisionReasonName(DecisionReason reason);

/*!
 * \brief Per-architecture L2 facts the policy is allowed to rely on.
 *
 * The legal modes are those of the CANN c_api enums the AscendC backend casts
 * the mode operand to: asc_load_l2_cache_mode on the two load routes and
 * asc_store_l2_cache_mode on the two store routes. A store mode and a load
 * mode that share a number mean different things, so they are kept apart.
 */
struct L2HwProfile {
  const char *arch = nullptr;
  int64_t l2_capacity_bytes = 0;
  std::vector<int> gm_to_ub_load_modes;
  std::vector<int> gm_to_l1_load_modes;
  std::vector<int> ub_to_gm_store_modes;
  std::vector<int> l0c_to_gm_store_modes;

  /*!
   * \brief Look up the profile of \p arch.
   * \return The profile, or nullptr when the arch has no verified facts.
   */
  static const L2HwProfile *Get(const std::string &arch);

  /*! \brief Modes the hardware accepts on \p path; empty for other paths. */
  const std::vector<int> &LegalModes(AccessPath path) const;

  /*! \brief Mode lowering uses for a copy on \p path without any cache
   *         annotation; unset when the path does not reach GM. */
  std::optional<int> PathDefault(AccessPath path) const;
};

/*! \brief Everything the policy may look at for one site. */
struct PolicyInput {
  AccessOperation operation = AccessOperation::kOther;
  AccessPath path = AccessPath::kUnknown;
  bool has_explicit_hint = false;
  int explicit_mode = 0;
  /*! \brief The access region is resolved; an unresolved one keeps default. */
  bool region_resolved = false;
  ReuseResult reuse = ReuseResult::kUnknown;
  EvidenceLevel evidence = EvidenceLevel::kUnknown;
  /*!
   * \brief Lower bound on the bytes that compete for L2 between two proven
   *        reads of this site's data; -1 when no such interval is proven.
   */
  int64_t retention_interval_bytes = -1;
};

/*! \brief Policy verdict for one site. */
struct PolicyDecision {
  DecisionSource source = DecisionSource::kDefault;
  DecisionReason reason = DecisionReason::kUnknownReuse;
  /*! \brief Mode recorded in l2_cache_ctrl; unset keeps the path default. */
  std::optional<int> mode;
  /*! \brief Human-readable provenance of the verdict. */
  std::string detail;
};

/*!
 * \brief Choose the cache mode for one GM access site.
 * \param input Access summary of the site.
 * \param profile Hardware profile of the target.
 * \return The mode to record, with the source and reason for the verdict.
 */
/*! \brief Whether \p path is a GM load route this version may optimize. */
bool IsOptimizableLoadPath(AccessPath path);

PolicyDecision DecideL2CachePolicy(const PolicyInput &input,
                                   const L2HwProfile &profile);

} // namespace ascend
} // namespace tl
} // namespace tvm

#endif // TVM_TL_ASCEND_TRANSFORM_L2_CACHE_POLICY_H_
