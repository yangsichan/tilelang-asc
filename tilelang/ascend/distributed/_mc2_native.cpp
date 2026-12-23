#ifdef TL_HAS_MC2_CCU_LAUNCH
#include <acl/acl.h>
#include <hccl/hccl.h>
#include <runtime/rt_external_kernel.h>

// HCCL fills the task group for the communicator's current MC2 tiling.
extern "C" HcclResult HcclGetCcuTaskInfo(HcclComm, void *, void *) __attribute__((weak));

extern "C" int tl_mc2_launch_ccu(HcclComm comm, void *tiling, aclrtStream *streams, uint32_t capacity) {
  if (!HcclGetCcuTaskInfo) return -1;
  rtCcuTaskGroup_t group{};
  auto status = HcclGetCcuTaskInfo(comm, tiling, &group);
  if (status != HCCL_SUCCESS) return status;
  if (!group.taskNum || group.taskNum > capacity || group.taskNum > FUSION_SUB_TASK_MAX_CCU_NUM) return -1;
  // Missions can wait on each other. Allocate independent streams before
  // submitting any task and leave them with the mesh for reuse and cleanup.
  for (uint32_t i = 0; i < group.taskNum; ++i) {
    if (!streams[i]) {
      int ret = aclrtCreateStream(&streams[i]);
      if (ret) return ret;
    }
  }
  for (uint32_t i = 0; i < group.taskNum; ++i) {
    int ret = rtCCULaunch(&group.ccuTaskInfo[i], streams[i]);
    if (ret) return ret;
  }
  return 0;
}
#endif

#ifdef TL_HAS_MC2_KFC_LAUNCH
#include <cstddef>
#include <cstdint>
#include <asc/hccl/internal/hccl_msg.h>
#include <runtime/runtime/kernel.h>

// CANN 9.1/9.2 opbase KFC launch for SDKs without Mc2CcKernelLaunch.
extern "C" int tl_mc2_launch_server(void *stream, void *context) {
  struct Arguments {
    HcclApi::CommKfcParamDesc descriptor{};
    uint64_t context;
    char library[32] = "libmc2_server.so";
    char kernel[32] = "Mc2ServerKernel";
    char op[32] = "GatherMc2AicpuKernel";
  };
  static_assert(offsetof(Arguments, context) == sizeof(uint64_t));
  Arguments host{};
  host.descriptor.version = 1;
  host.descriptor.itemNum = 1;
  host.context = reinterpret_cast<uint64_t>(context);

  rtAicpuArgsEx_t args{};
  args.args = &host;
  args.argsSize = sizeof(host);
  args.soNameAddrOffset = offsetof(Arguments, library);
  args.kernelNameAddrOffset = offsetof(Arguments, kernel);
  args.timeout = 60;
  return rtAicpuKernelLaunchExWithArgs(KERNEL_TYPE_AICPU_KFC, host.op, 1, &args, nullptr,
                                       stream, RT_KERNEL_USE_SPECIAL_TIMEOUT);
}
#endif
