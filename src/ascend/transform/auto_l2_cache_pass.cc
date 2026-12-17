/*!
 * \file tl/ascend/transform/auto_l2_cache_pass.cc
 * \brief AutoL2Cache: choose the L2 cache mode of Ascend DMA copies.
 *
 * The pass runs on semantic tl.tileop.ascend_copy calls and wires the three
 * stages together:
 *
 *   1. l2_cache_access_analysis   collect and normalize every GM access
 *   2. l2_cache_reuse_analysis    prove or refute reuse, with its evidence
 *   3. l2_cache_policy            decide a hardware mode, with its provenance
 *
 * A site that carries no user l2_cache_ctrl and whose verdict selects a mode
 * gets that mode recorded in the same annotation lowering already reads, so
 * the feature adds no rule to the shared lowering code. Every other verdict
 * keeps the path default and is a report in verbose mode.
 *
 * The pass itself is not gated on tl.enable_auto_l2_cache: the Ascend pipeline
 * only inserts it when that option is set, and a direct caller wants it to run.
 */

#include <tvm/ffi/reflection/registry.h>
#include <tvm/runtime/logging.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include "ascend/op/builtin.h"
#include "ascend/transform/l2_cache_access_analysis.h"
#include "ascend/transform/l2_cache_policy.h"
#include "ascend/transform/l2_cache_reuse_analysis.h"

#include <cstdint>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace tvm {
namespace tl {

using namespace tirx;

namespace ascend {

namespace {

/*! \brief Why a site received its mode; written only in verbose mode. */
constexpr const char *kPolicyReasonAnnotation = "l2_cache_policy_reason";

/*! \brief Decisions of the sites the pass rewrites, keyed by their call. */
using DecisionMap =
    std::unordered_map<Call, PolicyDecision, ObjectPtrHash, ObjectPtrEqual>;

/*! \brief Rewrite the annotated copies; everything else passes verbatim. */
class AutoL2CacheRewriter : public StmtExprMutator {
public:
  static PrimFunc Rewrite(PrimFunc func, const DecisionMap &decisions) {
    AutoL2CacheRewriter rewriter(decisions);
    func.CopyOnWrite()->body = rewriter(func->body);
    return func;
  }

private:
  explicit AutoL2CacheRewriter(const DecisionMap &decisions)
      : decisions_(decisions) {}

  PrimExpr VisitExpr_(const CallNode *op) final {
    auto it = decisions_.find(GetRef<Call>(op));
    if (it == decisions_.end()) {
      return StmtExprMutator::VisitExpr_(op);
    }
    const PolicyDecision &decision = it->second;
    Map<String, ObjectRef> annotations = op->annotations;
    if (decision.mode.has_value()) {
      annotations.Set(kL2CacheCtrlAnnotation,
                      IntImm(DataType::Int(32), decision.mode.value()));
    }
    if (!decision.detail.empty()) {
      annotations.Set(kPolicyReasonAnnotation, StringImm(decision.detail));
    }
    return Call(op->dtype, op->op, op->args, annotations, op->span);
  }

  const DecisionMap &decisions_;
};

/*! \brief Per-block cache pressure of one kernel, reported for diagnostics. */
struct CachePressure {
  /*! \brief Lower bound on the GM load bytes one block transfers. */
  int64_t load_bytes_per_block = 0;
  /*! \brief Lower bound on the bytes a proven reuse keeps live in one block. */
  int64_t reused_working_set_bytes = 0;
};

/*!
 * \brief Bound the cache pressure of \p collection.
 *
 * Block identifiers are not an execution order, so nothing here is multiplied
 * by the number of blocks: the result is what one block does on its own.
 */
CachePressure ComputeCachePressure(const AccessCollection &collection,
                                   const ReuseAnalysis &reuse) {
  CachePressure pressure;
  for (size_t i = 0; i < collection.sites.size(); ++i) {
    const AccessSite &site = collection.sites[i];
    if (site.operation != AccessOperation::kLoad) {
      continue;
    }
    if (site.bytes_per_block > 0) {
      pressure.load_bytes_per_block += site.bytes_per_block;
    }
    const SiteReuse &site_reuse = reuse.sites[i];
    if (site_reuse.result == ReuseResult::kReuse &&
        site_reuse.evidence == EvidenceLevel::kProven &&
        site.bytes_per_exec > 0) {
      pressure.reused_working_set_bytes += site.bytes_per_exec;
    }
  }
  return pressure;
}

/*! \brief One analyzed site with the verdict the policy reached for it. */
struct SiteReport {
  /*! \brief Index into AccessCollection::sites and ReuseAnalysis::sites. */
  size_t index = 0;
  PolicyDecision decision;
};

/*! \brief Analysis and decisions of one function. */
struct FunctionReport {
  AccessCollection collection;
  ReuseAnalysis reuse;
  CachePressure pressure;
  std::vector<SiteReport> sites;
  int64_t capacity_bytes = 0;
};

/*! \brief Run the three stages on \p func. */
FunctionReport AnalyzeFunction(const PrimFunc &func, const L2HwProfile &profile,
                               int64_t capacity_bytes) {
  FunctionReport report;
  report.capacity_bytes = capacity_bytes;
  report.collection = AccessCollection::Collect(func);
  report.reuse = ReuseAnalysis::Analyze(report.collection);
  report.pressure = ComputeCachePressure(report.collection, report.reuse);
  report.sites.reserve(report.collection.sites.size());
  for (size_t i = 0; i < report.collection.sites.size(); ++i) {
    const AccessSite &site = report.collection.sites[i];
    const SiteReuse &reuse = report.reuse.sites[i];
    PolicyInput input;
    input.operation = site.operation;
    input.path = site.path;
    input.has_explicit_hint = site.has_explicit_hint;
    input.explicit_mode = site.explicit_mode;
    input.region_resolved = site.region_resolved;
    input.reuse = reuse.result;
    input.evidence = reuse.evidence;
    input.retention_interval_bytes = reuse.retention_interval_bytes;
    SiteReport entry;
    entry.index = i;
    entry.decision = DecideL2CachePolicy(input, profile);
    report.sites.push_back(std::move(entry));
  }
  return report;
}

/*! \brief Whether the policy may record a mode on \p site. */
bool IsEligible(const AccessSite &site) {
  return site.call.defined() && !site.has_explicit_hint &&
         site.operation == AccessOperation::kLoad &&
         IsOptimizableLoadPath(site.path);
}

/*! \brief Escape a string for a JSON document. */
std::string JsonString(const std::string &text) {
  std::ostringstream os;
  os << '"';
  for (const char c : text) {
    switch (c) {
    case '"':
      os << "\\\"";
      break;
    case '\\':
      os << "\\\\";
      break;
    case '\n':
      os << "\\n";
      break;
    default:
      os << c;
    }
  }
  os << '"';
  return os.str();
}

/*! \brief Coverage counters of one function. */
struct Coverage {
  size_t total_sites = 0;
  size_t analyzed_sites = 0;
  size_t classified_sites = 0;
  size_t eligible_sites = 0;
  size_t hinted_sites = 0;
  int64_t eligible_bytes = 0;
  int64_t hinted_bytes = 0;
};

Coverage ComputeCoverage(const FunctionReport &report) {
  Coverage coverage;
  coverage.total_sites = report.collection.sites.size();
  for (const SiteReport &entry : report.sites) {
    const AccessSite &site = report.collection.sites[entry.index];
    const SiteReuse &reuse = report.reuse.sites[entry.index];
    // Every recorded site went through region resolution and the reuse
    // analysis, so an unresolved site still counts as analyzed.
    ++coverage.analyzed_sites;
    if (reuse.result != ReuseResult::kUnknown) {
      ++coverage.classified_sites;
    }
    if (!IsEligible(site)) {
      continue;
    }
    ++coverage.eligible_sites;
    const int64_t bytes = site.footprint_bytes > 0 ? site.footprint_bytes : 0;
    coverage.eligible_bytes += bytes;
    if (entry.decision.mode.has_value()) {
      ++coverage.hinted_sites;
      coverage.hinted_bytes += bytes;
    }
  }
  return coverage;
}

/*! \brief Render the analysis and decisions of one function as JSON. */
std::string RenderReport(const FunctionReport &report, const char *arch) {
  const Coverage coverage = ComputeCoverage(report);
  std::ostringstream os;
  os << "{";
  os << "\"arch\":" << JsonString(arch);
  os << ",\"l2_capacity_bytes\":" << report.capacity_bytes;
  os << ",\"total_gm_access_sites\":" << coverage.total_sites;
  os << ",\"analyzed_access_sites\":" << coverage.analyzed_sites;
  os << ",\"classified_access_sites\":" << coverage.classified_sites;
  os << ",\"eligible_access_sites\":" << coverage.eligible_sites;
  os << ",\"auto_hinted_access_sites\":" << coverage.hinted_sites;
  os << ",\"eligible_bytes\":" << coverage.eligible_bytes;
  os << ",\"auto_hinted_bytes\":" << coverage.hinted_bytes;
  os << ",\"load_bytes_per_block\":" << report.pressure.load_bytes_per_block;
  os << ",\"reused_working_set_bytes\":"
     << report.pressure.reused_working_set_bytes;
  os << ",\"proof_queries\":" << report.reuse.proof_queries;
  os << ",\"proof_budget_exhausted\":"
     << (report.reuse.proof_budget_exhausted ? "true" : "false");
  os << ",\"sites\":[";
  for (size_t i = 0; i < report.sites.size(); ++i) {
    const SiteReport &entry = report.sites[i];
    const AccessSite &site = report.collection.sites[entry.index];
    const SiteReuse &reuse = report.reuse.sites[entry.index];
    if (i != 0) {
      os << ",";
    }
    os << "{";
    os << "\"order\":" << site.order;
    os << ",\"buffer\":" << JsonString(site.buffer->name);
    os << ",\"operation\":" << JsonString(AccessOperationName(site.operation));
    os << ",\"path\":" << JsonString(AccessPathName(site.path));
    os << ",\"has_explicit_hint\":"
       << (site.has_explicit_hint ? "true" : "false");
    os << ",\"explicit_mode\":" << site.explicit_mode;
    os << ",\"region_resolved\":" << (site.region_resolved ? "true" : "false");
    os << ",\"footprint_known\":" << (site.footprint_known ? "true" : "false");
    os << ",\"bytes_per_exec\":" << site.bytes_per_exec;
    os << ",\"bytes_per_block\":" << site.bytes_per_block;
    os << ",\"footprint_bytes\":" << site.footprint_bytes;
    os << ",\"reuse\":" << JsonString(ReuseResultName(reuse.result));
    os << ",\"reuse_scope\":" << static_cast<int>(reuse.scope);
    os << ",\"evidence\":" << JsonString(EvidenceLevelName(reuse.evidence));
    os << ",\"retention_interval_bytes\":" << reuse.retention_interval_bytes;
    os << ",\"note\":" << JsonString(site.note);
    os << ",\"decision\":{";
    os << "\"source\":" << JsonString(DecisionSourceName(entry.decision.source));
    os << ",\"reason\":" << JsonString(DecisionReasonName(entry.decision.reason));
    os << ",\"mode\":"
       << (entry.decision.mode.has_value()
               ? std::to_string(entry.decision.mode.value())
               : std::string("null"));
    os << ",\"detail\":" << JsonString(entry.decision.detail);
    os << "}";
    os << ",\"conclusions\":[";
    for (size_t k = 0; k < reuse.conclusions.size(); ++k) {
      const Conclusion &conclusion = reuse.conclusions[k];
      if (k != 0) {
        os << ",";
      }
      os << "{";
      os << "\"kind\":" << JsonString(ConclusionKindName(conclusion.kind));
      os << ",\"relation\":"
         << JsonString(RegionRelationName(conclusion.relation));
      os << ",\"level\":" << JsonString(EvidenceLevelName(conclusion.level));
      os << ",\"other_site\":" << conclusion.other_site;
      os << ",\"detail\":" << JsonString(conclusion.detail);
      os << "}";
    }
    os << "]";
    os << "}";
  }
  os << "]}";
  return os.str();
}

/*! \brief The decisions the pass records, keyed by the call to rewrite. */
DecisionMap CollectDecisions(const FunctionReport &report, bool verbose) {
  DecisionMap decisions;
  for (const SiteReport &entry : report.sites) {
    const AccessSite &site = report.collection.sites[entry.index];
    if (!site.call.defined()) {
      continue;
    }
    if (entry.decision.mode.has_value()) {
      decisions.emplace(site.call, entry.decision);
      continue;
    }
    // A mode this pass recorded on an earlier run reads as a user hint now.
    // Keep the reason that run wrote instead of overwriting it.
    const bool has_reason =
        site.call->annotations.Get(kPolicyReasonAnnotation).has_value();
    if (verbose && !has_reason) {
      decisions.emplace(site.call, entry.decision);
    }
  }
  return decisions;
}

/*! \brief Log every verdict; verbose mode only. */
void LogReport(const FunctionReport &report) {
  const Coverage coverage = ComputeCoverage(report);
  LOG(INFO) << "[AutoL2Cache] sites=" << coverage.total_sites
            << ", classified=" << coverage.classified_sites
            << ", eligible=" << coverage.eligible_sites
            << ", hinted=" << coverage.hinted_sites
            << ", load_bytes_per_block=" << report.pressure.load_bytes_per_block
            << ", proof_queries=" << report.reuse.proof_queries;
  for (const SiteReport &entry : report.sites) {
    const AccessSite &site = report.collection.sites[entry.index];
    const SiteReuse &reuse = report.reuse.sites[entry.index];
    LOG(INFO) << "[AutoL2Cache] " << site.buffer->name << " "
              << AccessOperationName(site.operation) << " on "
              << AccessPathName(site.path) << ": reuse="
              << ReuseResultName(reuse.result) << " ("
              << EvidenceLevelName(reuse.evidence) << "), mode="
              << (entry.decision.mode.has_value()
                      ? std::to_string(entry.decision.mode.value())
                      : std::string("default"))
              << ", " << DecisionSourceName(entry.decision.source) << "/"
              << DecisionReasonName(entry.decision.reason) << ": "
              << entry.decision.detail;
  }
}

} // namespace

} // namespace ascend

using namespace tirx::transform;

/*!
 * \brief Select the L2 cache mode of every GM access site the policy can
 *        prove a verdict for.
 * \param arch NPU arch of the target, e.g. "dav-3510".
 *
 * An arch without a verified hardware profile leaves the function unchanged.
 * PassContext options:
 *   tl.l2_cache_size_bytes   overrides the profile's L2 capacity
 *   tl.auto_l2_cache_verbose log every verdict and record its reason
 */
tvm::transform::Pass AutoL2Cache(const String &arch) {
  auto pass_func = [arch](PrimFunc func, const IRModule &,
                          const PassContext &ctx) -> PrimFunc {
    const ascend::L2HwProfile *base_profile =
        ascend::L2HwProfile::Get(std::string(arch));
    if (base_profile == nullptr) {
      return func;
    }
    ascend::L2HwProfile profile = *base_profile;
    const int64_t capacity =
        ctx->GetConfig<IntImm>(kL2CacheSizeBytes,
                               IntImm(DataType::Int(64),
                                      profile.l2_capacity_bytes))
            .value()
            ->value;
    if (capacity >= 0) {
      profile.l2_capacity_bytes = capacity;
    }
    const bool verbose =
        ctx->GetConfig<Bool>(kAutoL2CacheVerbose, Bool(false)).value();
    const ascend::FunctionReport report =
        ascend::AnalyzeFunction(func, profile, profile.l2_capacity_bytes);
    if (verbose) {
      ascend::LogReport(report);
    }
    const ascend::DecisionMap decisions =
        ascend::CollectDecisions(report, verbose);
    if (decisions.empty()) {
      return func;
    }
    return ascend::AutoL2CacheRewriter::Rewrite(func, decisions);
  };
  return CreatePrimFuncPass(pass_func, 0, "tl.AutoL2Cache", {});
}

/*!
 * \brief Analyze a module and return the whole report as JSON, without
 *        rewriting anything.
 * \param mod Module whose PrimFuncs are analyzed.
 * \param arch NPU arch of the target, e.g. "dav-3510".
 * \param capacity_bytes L2 capacity the policy assumes; negative keeps the
 *        profile value.
 */
String AutoL2CacheReport(IRModule mod, String arch, int64_t capacity_bytes) {
  const ascend::L2HwProfile *base_profile =
      ascend::L2HwProfile::Get(std::string(arch));
  if (base_profile == nullptr) {
    return "{\"error\":\"unknown arch\"}";
  }
  ascend::L2HwProfile profile = *base_profile;
  if (capacity_bytes >= 0) {
    profile.l2_capacity_bytes = capacity_bytes;
  }
  std::ostringstream os;
  os << "{\"functions\":[";
  bool first = true;
  for (const auto &[gvar, base] : mod->functions) {
    const auto *func = base.as<PrimFuncNode>();
    if (func == nullptr) {
      continue;
    }
    if (!first) {
      os << ",";
    }
    first = false;
    os << "{\"name\":" << ascend::JsonString(gvar->name_hint) << ",\"report\":"
       << ascend::RenderReport(
              ascend::AnalyzeFunction(GetRef<PrimFunc>(func), profile,
                                      profile.l2_capacity_bytes),
              profile.arch)
       << "}";
  }
  os << "]}";
  return os.str();
}

/*!
 * \brief Decide one site from plain integers, for tests and probe programs
 *        that have no IR to analyze.
 *
 * Ordinals: operation 0..3 = load, store, atomic, other; path 0..4 = gm_to_ub,
 * ub_to_gm, gm_to_l1, l0c_to_gm, unknown; reuse 0..2 = reuse, no_reuse,
 * unknown; evidence 0..2 = proven, likely, unknown.
 */
String L2DecideCachePolicy(int64_t operation, int64_t path,
                           bool has_explicit_hint, int64_t explicit_mode,
                           bool region_resolved, int64_t reuse,
                           int64_t evidence,
                           int64_t retention_interval_bytes,
                           int64_t l2_capacity_bytes) {
  const ascend::L2HwProfile *base_profile =
      ascend::L2HwProfile::Get("dav-3510");
  ascend::L2HwProfile profile = *base_profile;
  if (l2_capacity_bytes >= 0) {
    profile.l2_capacity_bytes = l2_capacity_bytes;
  }
  ascend::PolicyInput input;
  input.operation = static_cast<ascend::AccessOperation>(operation);
  input.path = static_cast<ascend::AccessPath>(path);
  input.has_explicit_hint = has_explicit_hint;
  input.explicit_mode = static_cast<int>(explicit_mode);
  input.region_resolved = region_resolved;
  input.reuse = static_cast<ascend::ReuseResult>(reuse);
  input.evidence = static_cast<ascend::EvidenceLevel>(evidence);
  input.retention_interval_bytes = retention_interval_bytes;
  const ascend::PolicyDecision decision =
      ascend::DecideL2CachePolicy(input, profile);
  std::ostringstream os;
  os << "{";
  os << "\"source\":"
     << ascend::JsonString(ascend::DecisionSourceName(decision.source));
  os << ",\"reason\":"
     << ascend::JsonString(ascend::DecisionReasonName(decision.reason));
  os << ",\"mode\":"
     << (decision.mode.has_value() ? std::to_string(decision.mode.value())
                                   : std::string("null"));
  os << ",\"detail\":" << ascend::JsonString(decision.detail);
  os << "}";
  return os.str();
}
TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.transform.AutoL2Cache", AutoL2Cache);
  refl::GlobalDef().def("tl.transform.AutoL2CacheReport", AutoL2CacheReport);
  refl::GlobalDef().def("tl.transform.L2DecideCachePolicy", L2DecideCachePolicy);
}

} // namespace tl
} // namespace tvm
