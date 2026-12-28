#pragma once

#include <stdio.h>

#include "acl/acl.h"
#include "c_api/asc_simd.h"
#include "simt_api/asc_bf16.h"
#include "simt_api/asc_fp16.h"
#include "simt_api/asc_fp8.h"
#include "simt_api/asc_simt.h"
#include "tl_templates/ascend/ascend_fp8.h"
#include "tl_templates/ascend/numeric_limits.h"
#include "tl_templates/ascend/reduce.h"
#include "tl_templates/ascend/simd_inst.h"

// bfloat16/FP8 没有可用的隐式 float 提升（或 min/max 返回 float 导致 .data 失效），
// 为 SIMT 标量与向量逐 lane 的 T.min/T.max 提供返回原类型的重载。
#if (__NPU_ARCH__ == 3510) || (__NPU_ARCH__ == 5102) || (__NPU_ARCH__ == 9201) || (__NPU_ARCH__ == 9202)
TL_DEVICE bfloat16_t min(bfloat16_t x, bfloat16_t y) { return __hmin(x, y); }

TL_DEVICE bfloat16_t max(bfloat16_t x, bfloat16_t y) { return __hmax(x, y); }
#endif

namespace tl {

TL_DEVICE float_e4m3_t min(float_e4m3_t x, float_e4m3_t y) {
  return float_e4m3_t(::min(static_cast<float>(x), static_cast<float>(y)));
}

TL_DEVICE float_e4m3_t max(float_e4m3_t x, float_e4m3_t y) {
  return float_e4m3_t(::max(static_cast<float>(x), static_cast<float>(y)));
}

TL_DEVICE float_e5m2_t min(float_e5m2_t x, float_e5m2_t y) {
  return float_e5m2_t(::min(static_cast<float>(x), static_cast<float>(y)));
}

TL_DEVICE float_e5m2_t max(float_e5m2_t x, float_e5m2_t y) {
  return float_e5m2_t(::max(static_cast<float>(x), static_cast<float>(y)));
}

} // namespace tl

// Use standard unsigned types instead of macros to avoid conflicts with system
// headers
typedef unsigned int uint;
typedef unsigned char uchar;
typedef unsigned short ushort;

#define TILELANG_CHECK(stmt)                                                   \
  do {                                                                         \
    aclError __err = (stmt);                                                   \
    if (__err != ACL_SUCCESS) {                                                \
      snprintf(error_buf, ERROR_BUF_SIZE, "%s:%d: aclError %d", __FILE__,      \
               __LINE__, (int)__err);                                          \
      return -1;                                                               \
    }                                                                          \
  } while (0)

#define TILELANG_CHECK_LAST_ERROR(kernel_name)                                 \
  do {                                                                         \
    auto __err = aclrtGetLastError(ACL_RT_THREAD_LEVEL);                       \
    if (__err) {                                                               \
      snprintf(error_buf, ERROR_BUF_SIZE, kernel_name ": aclError %d",         \
               (int)__err);                                                    \
      return -1;                                                               \
    }                                                                          \
  } while (0)
