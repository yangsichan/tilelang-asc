#!/usr/bin/env bash
# Run from the checkout after sourcing CANN. Arguments are process-visible device IDs.
set -euo pipefail
if (( $# < 2 || $# > 8 )); then
    echo "usage: bash $0 DEVICE0 DEVICE1 [DEVICE...]" >&2
    exit 2
fi
cd "$(dirname "$0")/../../.."
sdk=${ASCEND_HOME_PATH:?Source the CANN set_env.sh first}
out=${MC2_BENCH_OUT:-build/mc2-all-gather/benchmark}
warmup=${MC2_WARMUP:-10}
iterations=${MC2_ITERATIONS:-100}
read -ra counts <<< "${MC2_COUNTS:-256 16384 262144 1048576}"
mkdir -p "$out"
export LD_LIBRARY_PATH="$PWD/build/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$PWD:${PYTHONPATH:-}:$(python -S -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
# Some source checkouts keep TVM FFI and test dependencies under build/.
deps="$PWD/build/mc2-all-gather/py$(python -S -c 'import sys; print("%d%d" % sys.version_info[:2])')"
if [[ -d "$deps/tvm_ffi" ]]; then
    export PYTHONPATH="$PWD:$deps:$PYTHONPATH"
fi
export TORCH_DEVICE_BACKEND_AUTOLOAD=${TORCH_DEVICE_BACKEND_AUTOLOAD:-0}
export TVM_FFI_DISABLE_TORCH_C_DLPACK=${TVM_FFI_DISABLE_TORCH_C_DLPACK:-1}
export HCCL_HOST_SOCKET_PORT_RANGE=${HCCL_HOST_SOCKET_PORT_RANGE:-auto}
export HCCL_NPU_SOCKET_PORT_RANGE=${HCCL_NPU_SOCKET_PORT_RANGE:-auto}

# Some SDK layouts expose the HCCL entry points through hcomm.
hccl=()
if [[ -e "$sdk/lib64/libhccl.so" ]]; then
    hccl=(-lhccl)
fi
g++ -std=c++20 -O2 -pthread -Wall -Wextra -Werror -D_GLIBCXX_USE_CXX11_ABI=0 \
  -Isrc -isystem "$sdk/include" -isystem "$sdk/include/hccl" -isystem "$sdk/include/hcomm" \
  -isystem "$sdk/pkg_inc" -isystem "$sdk/pkg_inc/runtime" -isystem "$sdk/asc" \
  -isystem "$sdk/asc/include" -isystem "$sdk/asc/include/adv_api" testing/ascend/target/mc2_all_gather_runner.cpp \
  -L"$sdk/lib64" -Wl,--no-as-needed -lascendcl -lruntime -lmc2_client "${hccl[@]}" -lhcomm \
  -ltiling_api -lplatform -lc_sec -lunified_dlog -lregister -o "$out/runner"

for count in "${counts[@]}"; do
    [[ "$count" =~ ^[0-9]+$ ]] || { echo "Invalid FP32 count: $count" >&2; exit 2; }
    pair="$out/$#-$count"
    python -S testing/ascend/target/test_mc2_all_gather.py "$#" "$pair" --compare-sample --send-count "$count"
    timeout -k 5s "${MC2_TIMEOUT:-180s}" "$out/runner" --benchmark "$pair" "$warmup" "$iterations" "$@" \
        2>&1 | tee "$pair/benchmark.log"
done
