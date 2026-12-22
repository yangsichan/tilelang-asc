/*!
 * \file tl/ascend/target_utils.h
 * \brief Ascend target attribute helpers.
 */

#ifndef TVM_TL_ASCEND_TARGET_UTILS_H_
#define TVM_TL_ASCEND_TARGET_UTILS_H_

#include <cstdint>
#include <optional>

#include <tvm/runtime/data_type.h>
#include <tvm/target/target.h>

#include "support/check.h"

namespace tvm {
namespace tl {

constexpr int64_t kAscendUBMemoryBytes = 248 * 1024;
constexpr int64_t kAscendSimtContextBytes = 32 * 1024;
constexpr int64_t kAscendL1MemoryBytes = 512 * 1024;
constexpr int64_t kAscendL0ABMemoryBytes = 64 * 1024;
constexpr int64_t kAscendL0CMemoryBytes = 256 * 1024;
// Standalone passes may run outside the Python pipeline's Target scope.
class AscendTargetScope {
public:
  explicit AscendTargetScope(const ffi::Optional<Target> &bound) {
    if (bound && bound.value()->kind->name == "ascend" &&
        (bound.value()->attrs.count("arch") ||
         bound.value()->attrs.count("mcpu")))
      scope_.emplace(bound.value());
  }

private:
  std::optional<With<Target>> scope_;
};

// Python resolves the device once and binds the canonical architecture.
// Standalone passes on unbound IR retain the original A5 semantics.
inline int AscendAivCount(Target target = Target::Current(true)) {
  if (!target.defined())
    return 2;
  auto arch = target->GetAttr<ffi::String>("arch");
  if (!arch.has_value())
    arch = target->GetAttr<ffi::String>("mcpu");
  if (!arch.has_value() || arch.value() == "dav-3510")
    return 2;
  ICHECK(arch.value() == "dav-920r1" || arch.value() == "dav-9201")
      << "Unsupported Ascend architecture: " << arch.value();
  return 1;
}

inline int64_t AscendSSMemoryBytes() {
  return AscendAivCount() == 1 ? 2048 : 3072;
}

bool TargetIsAscend(Target target);
// Whether the target selects PTO codegen within the Ascend architecture
// ("ascend" kind + "pto" in target keys). Mirrors Python target_is_pto.
bool TargetIsPTO(Target target);
bool IsAscendVectorizableFP8(DataType dtype);

} // namespace tl
} // namespace tvm

#endif // TVM_TL_ASCEND_TARGET_UTILS_H_
