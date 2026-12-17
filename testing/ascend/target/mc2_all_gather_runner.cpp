// True multi-card test for the generated T.mc2_all_gather AIV kernel.
#include <acl/acl.h>
#include <hccl/hccl_comm.h>
#include <hccl/hccl_ex.h>
#include <hccl/hccl_res.h>
#include <hccl/hcomm_primitives.h>
#include <asc/hccl/internal/hccl_msg.h>
#include <runtime/runtime/kernel.h>
#include <tiling/hccl/hccl_tiling.h>
#include <tl_templates/ascend/mc2_all_gather_abi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

namespace {
constexpr uint64_t kSendCount = 256;
constexpr size_t kSplitCount = 300;  // Two 128-element rounds and one 44-element tail.
constexpr size_t kSplitStride = 320;
constexpr size_t kPad = 8;
constexpr float kCanary = -731;
constexpr int32_t kStreamTimeoutMs = 20000;
constexpr uint8_t kAicpuTs = 2;
constexpr auto kSymbol = "mc2_all_gather_kernel";

constexpr size_t kMaxBenchRanks = 8;

struct Group {
  double elapsed[kMaxBenchRanks];  // Each child publishes one duration before the barrier.
  pthread_barrier_t barrier;
  HcclRootInfo root;
};

void check(int result, const char *call) {
  if (result != 0)
    throw std::runtime_error(std::string(call) + " returned " + std::to_string(result));
}
#define CHECK(call) check(static_cast<int>(call), #call)

void meet(Group &group) {
  int result = pthread_barrier_wait(&group.barrier);
  if (result != PTHREAD_BARRIER_SERIAL_THREAD)
    check(result, "rank barrier");
}

struct DeviceBuffer {
  void *ptr = nullptr;
  explicit DeviceBuffer(size_t bytes) {
    CHECK(aclrtMalloc(&ptr, bytes, ACL_MEM_MALLOC_NORMAL_ONLY));
  }
  ~DeviceBuffer() { aclrtFree(ptr); }
  DeviceBuffer(const DeviceBuffer &) = delete;
  DeviceBuffer &operator=(const DeviceBuffer &) = delete;
};

struct Rank {
  uint32_t id;
  uint32_t world_size;
  int32_t device;
};

enum class Mode { Consumer, Sample, Split, Dynamic, Benchmark };

struct SampleConfig {
  std::vector<char> reference;
  size_t count = kSendCount;
  int warmup = 0;
  int iterations = 0;
};

struct KernelImage {
  std::vector<char> binary;
  Mode mode;
  SampleConfig sample{};
};

class Client {
 public:
  Client(const Rank &rank, Group &group) {
    CHECK(aclInit(nullptr));
    CHECK(aclrtSetDevice(rank.device));
    int32_t physical = -1;
    CHECK(aclrtGetPhyDevIdByUserDevId(rank.device, &physical));
    std::printf("rank=%u user_device=%d physical_device=%d\n", rank.id, rank.device, physical);
    if (rank.id == 0)
      CHECK(HcclGetRootInfo(&group.root));
    meet(group);
    CHECK(HcclCommInitRootInfo(rank.world_size, &group.root, rank.id, &comm));
    std::printf("rank=%u HCCL communicator initialized\n", rank.id);
    CHECK(aclrtCreateStream(&aiv));
    ThreadConfig config{};
    CHECK(ThreadConfigInit(&config, 1));
    config.notifyNumPerThread = 2;
    CHECK(HcclThreadAcquireWithConfig(comm, COMM_ENGINE_CPU, 1, THREAD_TYPE_TS, &config, &unfold));
    CHECK(HcclThreadResGetInfo(comm, unfold, THREAD_RES_TYPE_STREAM, sizeof(server), &server));
  }

  void order_server_after_aiv() const {
    ThreadHandle main = 0;
    CHECK(HcclThreadAcquireWithStream(comm, COMM_ENGINE_CPU_TS, aiv, 61, &main));
    CHECK(HcommThreadNotifyWaitOnThread(unfold, 0, UINT32_MAX));
    CHECK(HcommThreadNotifyRecordOnThread(main, unfold, 0));
  }

  void finish() const {
    CHECK(aclrtSynchronizeStreamWithTimeout(aiv, kStreamTimeoutMs));
    CHECK(aclrtSynchronizeStreamWithTimeout(server, kStreamTimeoutMs));
    CHECK(aclrtDestroyStream(aiv));
    CHECK(HcclCommDestroy(comm));
  }

  HcclComm comm = nullptr;
  aclrtStream aiv = nullptr;
  aclrtStream server = nullptr;

 private:
  ThreadHandle unfold = 0;
};

// The standalone launch follows the CANN 9.1 opbase KFC argument ABI.
void launch_server(aclrtStream stream, uint64_t context) {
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
  host.context = context;

  rtAicpuArgsEx_t args{};
  args.args = &host;
  args.argsSize = sizeof(host);
  args.soNameAddrOffset = offsetof(Arguments, library);
  args.kernelNameAddrOffset = offsetof(Arguments, kernel);
  args.timeout = 60;
  CHECK(rtAicpuKernelLaunchExWithArgs(KERNEL_TYPE_AICPU_KFC, host.op, 1, &args, nullptr,
                                    stream, RT_KERNEL_USE_SPECIAL_TIMEOUT));
}

void upload(void *dst, const void *src, size_t bytes) {
  CHECK(aclrtMemcpy(dst, bytes, src, bytes, ACL_MEMCPY_HOST_TO_DEVICE));
}
void download(void *dst, const void *src, size_t bytes) {
  CHECK(aclrtMemcpy(dst, bytes, src, bytes, ACL_MEMCPY_DEVICE_TO_HOST));
}

uint64_t prepare_mc2(const Client &client, tl::mc2::Tiling &tiling) {
  char group[128]{};
  CHECK(HcclGetCommName(client.comm, group));
  AscendC::Mc2CcTilingConfig config(group, HCCL_CMD_ALLGATHER, "AllGather=level0:fullmesh",
                                    0, HCCL_DATA_TYPE_FP32, HCCL_DATA_TYPE_FP32, kAicpuTs);
  CHECK(config.GetTiling(tiling.init));
  CHECK(config.GetTiling(tiling.all_gather));
  void *context = nullptr;
  CHECK(HcclAllocComResourceByTiling(client.comm, client.aiv, &tiling, &context));
  if (context == nullptr)
    throw std::runtime_error("MC2 allocation returned an empty communication context");
  return reinterpret_cast<uint64_t>(context);
}

// Keep the P0 table and its pointed-to tiling alive through device completion.
struct Mc2Launch {
  using Table = tl::dist_p0::Launch;
  static_assert(sizeof(Table) % alignof(uint64_t) == 0);
  DeviceBuffer record{sizeof(Table) + sizeof(tl::mc2::Tiling)};
  uint64_t context;

  Mc2Launch(const Client &client, std::array<void *, 3> windows) {
    tl::mc2::Tiling tiling{};
    context = prepare_mc2(client, tiling);
    Table table{};
    table.context = context;
    table.init_tiling = reinterpret_cast<uint64_t>(record.ptr) + sizeof(Table);
    for (size_t i = 0; i < windows.size(); ++i)
      table.gm[i] = reinterpret_cast<uint64_t>(windows[i]);
    upload(record.ptr, &table, sizeof(table));
    upload(reinterpret_cast<void *>(table.init_tiling), &tiling, sizeof(tiling));
  }

  void start(const Client &client, Group &group) const {
    meet(group);
    client.order_server_after_aiv();
    launch_server(client.server, context);
  }
};

float payload(uint32_t rank, size_t element) {
  return static_cast<float>(rank * 1024 + element);
}

void verify(const Rank &rank, const std::vector<float> &gathered, const std::vector<float> &used) {
  for (size_t i = 0; i < kPad; ++i) {
    if (gathered[i] != kCanary || gathered[kPad + used.size() + i] != kCanary)
      throw std::runtime_error("MC2 AllGather wrote outside its output slice");
  }
  for (size_t i = 0; i < used.size(); ++i) {
    const auto expected = payload(i / kSendCount, i % kSendCount);
    if (gathered[kPad + i] != expected || used[i] != expected + 1)
      throw std::runtime_error("MC2 result or in-kernel consumer mismatch at " + std::to_string(i) +
                               ": gathered=" + std::to_string(gathered[kPad + i]) +
                               " consumed=" + std::to_string(used[i]) +
                               " expected=" + std::to_string(expected));
  }
  std::printf("rank=%u MC2 AllGather %zu elements, in-kernel consumer and canaries PASS\n",
              rank.id, used.size());
}

class LoadedKernel {
 public:
  explicit LoadedKernel(const std::vector<char> &image) {
    CHECK(aclrtBinaryLoadFromData(image.data(), image.size(), nullptr, &binary_));
    const auto status = aclrtBinaryGetFunction(binary_, kSymbol, &function_);
    if (status != ACL_SUCCESS) {
      aclrtBinaryUnLoad(binary_);
      check(status, "aclrtBinaryGetFunction");
    }
  }

  template <typename Args>
  void launch(aclrtStream stream, Args &args) const {
    CHECK(aclrtLaunchKernelWithHostArgs(function_, 1, stream, nullptr, &args, sizeof(args), nullptr, 0));
  }

  void unload() { CHECK(aclrtBinaryUnLoad(std::exchange(binary_, nullptr))); }
  ~LoadedKernel() {
    if (binary_)
      aclrtBinaryUnLoad(binary_);
  }
  LoadedKernel(const LoadedKernel &) = delete;
  LoadedKernel &operator=(const LoadedKernel &) = delete;

 private:
  aclrtBinHandle binary_ = nullptr;
  aclrtFuncHandle function_ = nullptr;
};

template <typename Args>
void launch_kernel(const Client &client, const std::vector<char> &image, Args args) {
  LoadedKernel kernel(image);
  kernel.launch(client.aiv, args);
  CHECK(aclrtSynchronizeStreamWithTimeout(client.aiv, kStreamTimeoutMs));
  kernel.unload();
}

std::vector<float> sample_input(uint32_t rank, Mode mode, size_t count) {
  if (mode == Mode::Sample)
    return std::vector<float>(count, static_cast<float>(rank + 1));
  std::vector<float> input(kSplitCount);
  for (size_t i = 0; i < input.size(); ++i)
    input[i] = payload(rank, i);
  return input;
}

void verify_sample(const Rank &rank, const std::vector<float> &gathered, Mode mode) {
  const size_t stride = gathered.size() / rank.world_size;
  for (uint32_t source = 0; source < rank.world_size; ++source) {
    const auto expected = sample_input(source, mode, stride);
    for (size_t i = 0; i < stride; ++i) {
      const size_t index = source * stride + i;
      const float value = i < expected.size() ? expected[i] : kCanary;
      if (gathered[index] != value)
        throw std::runtime_error("AllGather mismatch at element " + std::to_string(index) +
                                 " from rank " + std::to_string(source));
    }
  }
  if (mode == Mode::Sample)
    std::printf("rank=%u AllGather sample %zu elements PASS\n", rank.id, gathered.size());
  else
    std::printf("rank=%u AllGather %s %zu elements, stride %zu, gap canaries PASS\n",
                rank.id, mode == Mode::Dynamic ? "dynamic" : "split", rank.world_size * kSplitCount, kSplitStride);
}

// Match the device parameter order after host/device splitting.
struct DynamicArgs {
  void *input;
  void *output;
  int32_t repeat;
  int32_t send_count;
  int32_t stride_count;
  void *launch;
};
static_assert(offsetof(DynamicArgs, launch) == 32);

void run_sample(const Rank &rank, Group &group, const KernelImage &kernel) {
  Client client(rank, group);
  const auto input = sample_input(rank.id, kernel.mode, kernel.sample.count);
  const size_t stride = kernel.mode == Mode::Sample ? input.size() : kSplitStride;
  std::vector<float> gathered(rank.world_size * stride, kCanary);
  const auto send_bytes = input.size() * sizeof(float);
  const auto recv_bytes = gathered.size() * sizeof(float);
  DeviceBuffer send(send_bytes), recv(recv_bytes);
  upload(send.ptr, input.data(), send_bytes);
  upload(recv.ptr, gathered.data(), recv_bytes);

  const Mc2Launch launch(client, {send.ptr, recv.ptr});
  launch.start(client, group);
  if (kernel.mode == Mode::Dynamic) {
    DynamicArgs args{send.ptr, recv.ptr, 2, kSplitCount / 2, kSplitStride, launch.record.ptr};
    launch_kernel(client, kernel.binary, args);
  } else {
    launch_kernel(client, kernel.binary, std::array{send.ptr, recv.ptr, launch.record.ptr});
  }
  client.finish();
  std::printf("rank=%u MC2 Server stream synchronized\n", rank.id);
  download(gathered.data(), recv.ptr, recv_bytes);
  verify_sample(rank, gathered, kernel.mode);
}

void run_rank(const Rank &rank, Group &group, const std::vector<char> &image) {
  Client client(rank, group);
  const size_t count = rank.world_size * kSendCount;
  std::vector<float> input(kSendCount + 2 * kPad, kCanary);
  std::vector<float> gathered(count + 2 * kPad, kCanary), used(count, kCanary);
  for (size_t i = 0; i < kSendCount; ++i)
    input[kPad + i] = payload(rank.id, i);
  const size_t input_bytes = input.size() * sizeof(float);
  const size_t gathered_bytes = gathered.size() * sizeof(float);
  const size_t used_bytes = used.size() * sizeof(float);
  DeviceBuffer send(input_bytes), recv(gathered_bytes), consumer(used_bytes);
  upload(send.ptr, input.data(), input_bytes);
  upload(recv.ptr, gathered.data(), gathered_bytes);
  upload(consumer.ptr, used.data(), used_bytes);

  const Mc2Launch launch(client, {send.ptr, recv.ptr, consumer.ptr});
  launch.start(client, group);
  launch_kernel(client, image, std::array{send.ptr, recv.ptr, consumer.ptr, launch.record.ptr});
  download(gathered.data(), recv.ptr, gathered_bytes);
  download(used.data(), consumer.ptr, used_bytes);
  verify(rank, gathered, used);
  meet(group);
  client.finish();
}

// Binary loading, server launch, host copies and result checks are outside the events.
struct EventTimer {
  aclrtEvent start = nullptr;
  aclrtEvent stop = nullptr;

  EventTimer() {
    CHECK(aclrtCreateEventExWithFlag(&start, ACL_EVENT_TIME_LINE));
    CHECK(aclrtCreateEventExWithFlag(&stop, ACL_EVENT_TIME_LINE));
  }
  ~EventTimer() {
    aclrtDestroyEvent(start);
    aclrtDestroyEvent(stop);
  }
  EventTimer(const EventTimer &) = delete;
  EventTimer &operator=(const EventTimer &) = delete;

  double measure(const Client &client, const LoadedKernel &kernel, std::array<void *, 3> args) const {
    CHECK(aclrtRecordEvent(start, client.aiv));
    kernel.launch(client.aiv, args);
    CHECK(aclrtRecordEvent(stop, client.aiv));
    CHECK(aclrtSynchronizeStreamWithTimeout(client.aiv, kStreamTimeoutMs));
    CHECK(aclrtSynchronizeStreamWithTimeout(client.server, kStreamTimeoutMs));
    float ms = 0;
    CHECK(aclrtEventElapsedTime(&ms, start, stop));
    if (!std::isfinite(ms) || ms <= 0)
      throw std::runtime_error("invalid MC2 event duration");
    return ms * 1000.0;
  }
};

struct BenchmarkBuffers {
  std::vector<float> expected;
  std::vector<float> output;
  DeviceBuffer send, recv;

  BenchmarkBuffers(const Rank &rank, size_t count)
      : expected(rank.world_size * count), output(expected.size()),
        send(count * sizeof(float)), recv(output.size() * sizeof(float)) {
    // Each rank has a separate range of exactly representable FP32 values.
    for (size_t i = 0; i < expected.size(); ++i)
      expected[i] = static_cast<float>((i / count + 1) * (1U << 20) + (i % count) % (1U << 20));
    upload(send.ptr, expected.data() + rank.id * count, count * sizeof(float));
  }

  void reset() {
    std::fill(output.begin(), output.end(), kCanary);
    upload(recv.ptr, output.data(), output.size() * sizeof(float));
  }

  void verify(const char *name) {
    download(output.data(), recv.ptr, output.size() * sizeof(float));
    const auto mismatch = std::mismatch(output.begin(), output.end(), expected.begin());
    if (mismatch.first != output.end())
      throw std::runtime_error(std::string(name) + " mismatch at " + std::to_string(mismatch.first - output.begin()));
  }
};

constexpr std::array<const char *, 2> kNames{"tilelang", "ascendc"};
using Samples = std::array<std::vector<double>, 2>;

double report_latency(const char *name, std::vector<double> &values) {
  std::sort(values.begin(), values.end());
  const auto n = values.size();
  const double median = (values[(n - 1) / 2] + values[n / 2]) / 2;
  const double p90 = values[(9 * n + 9) / 10 - 1];
  const double mean = std::accumulate(values.begin(), values.end(), 0.0) / n;
  std::printf("MC2_BENCH %s n=%zu p50_us=%.3f p90_us=%.3f mean_us=%.3f\n", name, n, median, p90, mean);
  return median;
}

void report_benchmark(Samples &samples, const SampleConfig &bench, uint32_t ranks) {
  std::printf("MC2_BENCH ranks=%u fp32_per_rank=%zu warmup=%d verified=PASS\n", ranks, bench.count, bench.warmup);
  for (int i = 0; i < bench.iterations; ++i)
    std::printf("MC2_PAIR %d tilelang_us=%.3f ascendc_us=%.3f\n", i, samples[0][i], samples[1][i]);
  const double dsl = report_latency(kNames[0], samples[0]);
  const double direct = report_latency(kNames[1], samples[1]);
  std::printf("MC2_BENCH p50_tilelang_over_ascendc=%.4f latency_delta_pct=%+.2f\n",
              dsl / direct, (dsl / direct - 1) * 100);
}

void run_benchmark(const Rank &rank, Group &group, const KernelImage &kernel) {
  const auto &bench = kernel.sample;
  Client client(rank, group);
  LoadedKernel dsl(kernel.binary), direct(bench.reference);
  const std::array kernels{&dsl, &direct};
  const EventTimer timer;
  BenchmarkBuffers buffers(rank, bench.count);
  const Mc2Launch launch(client, {buffers.send.ptr, buffers.recv.ptr});
  const std::array args{buffers.send.ptr, buffers.recv.ptr, launch.record.ptr};
  Samples samples;
  for (int i = -bench.warmup; i < bench.iterations; ++i) {
    for (int j = 0; j < 2; ++j) {
      // Alternate AB/BA on all ranks, including warm-up pairs.
      const int variant = j ^ ((i + bench.warmup) & 1);
      buffers.reset();
      launch.start(client, group);
      meet(group);
      group.elapsed[rank.id] = timer.measure(client, *kernels[variant], args);
      buffers.verify(kNames[variant]);
      meet(group);
      if (rank.id == 0 && i >= 0)
        samples[variant].push_back(*std::max_element(group.elapsed, group.elapsed + rank.world_size));
    }
  }
  client.finish();
  dsl.unload();
  direct.unload();
  meet(group);
  if (rank.id == 0)
    report_benchmark(samples, bench, rank.world_size);
}

bool join_ranks(std::set<pid_t> children, bool ok) {
  while (!children.empty()) {
    if (!ok)
      for (pid_t child : children)
        kill(child, SIGTERM);
    int status = 0;
    const pid_t child = waitpid(-1, &status, 0);
    if (child < 0 && errno == EINTR)
      continue;
    if (child < 0)
      return false;
    children.erase(child);
    ok = ok && WIFEXITED(status) && WEXITSTATUS(status) == 0;
  }
  return ok;
}

bool launch_ranks(const std::vector<int32_t> &devices, Group &group, const KernelImage &kernel) {
  std::set<pid_t> children;
  const uint32_t world = devices.size();
  for (uint32_t rank = 0; rank < world; ++rank) {
    const pid_t child = fork();
    if (child < 0)
      return join_ranks(children, false);
    if (child == 0) {
      try {
        const Rank binding{rank, world, devices[rank]};
        if (kernel.mode == Mode::Benchmark)
          run_benchmark(binding, group, kernel);
        else if (kernel.mode != Mode::Consumer)
          run_sample(binding, group, kernel);
        else
          run_rank(binding, group, kernel.binary);
        CHECK(aclFinalize());
        std::_Exit(0);
      } catch (const std::exception &error) {
        std::fprintf(stderr, "rank=%u %s\n", rank, error.what());
        std::_Exit(1);
      }
    }
    children.insert(child);
  }
  return join_ranks(children, true);
}

Group *make_group(size_t size) {
  void *memory = mmap(nullptr, sizeof(Group), PROT_READ | PROT_WRITE,
                      MAP_SHARED | MAP_ANONYMOUS, -1, 0);
  if (memory == MAP_FAILED)
    throw std::runtime_error("cannot allocate shared rank state");
  auto *group = static_cast<Group *>(memory);
  pthread_barrierattr_t attr;
  CHECK(pthread_barrierattr_init(&attr));
  CHECK(pthread_barrierattr_setpshared(&attr, PTHREAD_PROCESS_SHARED));
  CHECK(pthread_barrier_init(&group->barrier, &attr, size));
  CHECK(pthread_barrierattr_destroy(&attr));
  return group;
}
std::vector<char> read_image(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  std::vector<char> image{std::istreambuf_iterator<char>(in), {}};
  if (image.size() < 4 || image[0] != 0x7f || image[1] != 'E' || image[2] != 'L' || image[3] != 'F')
    throw std::runtime_error("missing device ELF: " + path);
  return image;
}

int parse_rounds(const std::string &value, int minimum) {
  size_t end = 0;
  const int count = std::stoi(value, &end);
  if (end != value.size() || count < minimum || count > 100000)
    throw std::runtime_error("invalid benchmark round count");
  return count;
}

size_t read_sample_count(const std::filesystem::path &dir, size_t world) {
  std::ifstream metadata(dir / "sample.txt");
  size_t ranks = 0, count = 0;
  if (!(metadata >> ranks >> count) || world != ranks || world > kMaxBenchRanks || !count || count > (1U << 24))
    throw std::runtime_error("invalid sample.txt or wrong rank count; regenerate with --compare-sample");
  return count;
}

KernelImage read_kernel(Mode mode, char **argv, size_t world) {
  if (mode == Mode::Benchmark) {
    const std::string dir = argv[2];
    const auto count = read_sample_count(dir, world);
    SampleConfig bench{read_image(dir + "/ascendc.aibin"), count, parse_rounds(argv[3], 0), parse_rounds(argv[4], 1)};
    return {read_image(dir + "/tilelang.aibin"), mode, std::move(bench)};
  }
  const std::filesystem::path path = argv[mode == Mode::Consumer ? 1 : 2];
  KernelImage kernel{read_image(path.string()), mode};
  // Original standalone 256-element samples predate the pair metadata.
  if (mode == Mode::Sample && std::filesystem::exists(path.parent_path() / "sample.txt"))
    kernel.sample.count = read_sample_count(path.parent_path(), world);
  return kernel;
}

} // namespace

int main(int argc, char **argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  try {
    Mode mode = Mode::Consumer;
    if (argc > 1 && std::string_view(argv[1]) == "--sample")
      mode = Mode::Sample;
    else if (argc > 1 && std::string_view(argv[1]) == "--split")
      mode = Mode::Split;
    else if (argc > 1 && std::string_view(argv[1]) == "--dynamic")
      mode = Mode::Dynamic;
    else if (argc > 1 && std::string_view(argv[1]) == "--benchmark")
      mode = Mode::Benchmark;
    const int device_arg = mode == Mode::Benchmark ? 5 : (mode == Mode::Consumer ? 2 : 3);
    if (argc < device_arg + 2)
      throw std::runtime_error(
          "usage: mc2_all_gather_runner [--sample|--split|--dynamic] KERNEL.aibin DEVICE0 DEVICE1 [DEVICE...]\n"
          "       mc2_all_gather_runner --benchmark PAIR_DIR WARMUP ITERATIONS DEVICE0 DEVICE1 [DEVICE...]");
    std::vector<int32_t> devices;
    for (int i = device_arg; i < argc; ++i)
      devices.push_back(std::stoi(argv[i]));
    if (std::set<int32_t>(devices.begin(), devices.end()).size() != devices.size())
      throw std::runtime_error("device IDs must be distinct");
    if (mode == Mode::Dynamic && devices.size() != 3)
      throw std::runtime_error("the dynamic sample expects three ranks");
    const auto kernel = read_kernel(mode, argv, devices.size());
    auto *group = make_group(devices.size());
    const bool ok = launch_ranks(devices, *group, kernel);
    // Child failure can leave other ranks blocked inside the process-shared barrier.
    if (ok)
      pthread_barrier_destroy(&group->barrier);
    munmap(group, sizeof(Group));
    return ok ? 0 : 1;
  } catch (const std::exception &error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}
