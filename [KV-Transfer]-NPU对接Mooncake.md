# 老方案

# 新方案



## 测试脚本

env.sh
```shell
#!/usr/bin/env bash
set -eo pipefail

export PYTHON_BIN=/usr/local/python3.12.13/bin/python3

export MODEL_PATH=/mnt/share/weight/DeepSeek-V4-Flash
export SERVED_MODEL_NAME=v4

# SGLang 源码
export PYTHONPATH="/mnt/share/c00985000/code-moon/sglang/python${PYTHONPATH:+:$PYTHONPATH}"

# 本机业务 IP
export PD_HOST_IP=172.27.27.113
export MOONCAKE_LOCAL_HOSTNAME="$PD_HOST_IP"

# Mooncake + TENT + MemFabric
export MC_USE_TENT=1
export MC_STORE_MEMCPY=0
export MF_PROTOCOL=device_urma

export MOONCAKE_PROTOCOL=ascend
export ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE=true
export MF_TRANSFER_TIMEOUT=10000

# A5 / Ascend 950DT
export ASCEND_USE_FIA=1

# export ASCEND_MF_TRANSFER_PROTOCOL="device_urma"
# export ASCEND_MF_STORE_URL="tcp://127.0.0.1:24667"
# export MF_CONFIG_STORE_URL="tcp://127.0.0.1:24667"
# export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
# export ASCEND_USE_FIA=1
export SGLANG_NPU_FORWARD_NATIVE_GEMMA_RMS_NORM=1


export IS_DEEPSEEK_V4=1

# Ascend DSV4 算子路径
export USE_FUSED_HC_PRE_ASCENDC=1
export SGLANG_DSV4_NPU_FUSED_COMPRESSOR=1

# 避免走 CUDA JIT Hash TopK（已由本地源码确认）
export SGLANG_OPT_USE_FUSED_HASH_TOPK=False

# 禁用参考脚本未使用的 TileLang mHC 路径
export SGLANG_OPT_USE_TILELANG_MHC_PRE=False
export SGLANG_OPT_USE_TILELANG_MHC_POST=False

# 其余参考脚本中的计算兼容性配置
export SGLANG_OPT_USE_OVERLAP_STORE_CACHE=False
export SGLANG_OPT_FUSE_WQA_WKV=0
export SGLANG_OPT_BF16_FP32_GEMM_ALGO=torch
export SGLANG_OPT_DEEPGEMM_HC_PRENORM=False
export SGLANG_OPT_FP8_WO_A_GEMM=False

# NPU Runtime
export STREAMS_PER_DEVICE=32
export TASK_QUEUE_ENABLE=1
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=0
# Ascend 环境
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/memfabric_hybrid/set_env.sh

# 仅用于定位 NPU 算子异常
# export ASCEND_LAUNCH_BLOCKING=1

export SGLANG_TORCH_PROFILER_DIR="./sglang_profile1/"
export SGLANG_PROFILE_WITH_STACK=False
# TENT 配置
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export MC_TENT_CONF="$SCRIPT_DIR/memfabric_tent.json"

#
# 加载两个自定义算子包
source /usr/local/Ascend/ascend-toolkit/latest/opp/vendors/custom_transformer/bin/set_env.bash
source /usr/local/Ascend/ascend-toolkit/latest/opp/vendors/customize/bin/set_env.bash
# 清理可能干扰本次验证的旧配置
unset MC_FORCE_TCP
unset MF_DATA_OP_TYPE
unset SGLANG_MF_SPLIT_PROTOCOLS
unset SGLANG_HICACHE_MOONCAKE_MEMFABRIC_PROTOCOL
unset MC_MEMFABRIC_SDMA_OFFLOAD_POOL
unset MC_MEMFABRIC_SDMA_POOL_BYTES
unset SGLANG_MF_AUDIT_ONLY
unset SGLANG_HICACHE_MOONCAKE_CONFIG_PATH
unset SGLANG_HICACHE_MOONCAKE_REUSE_TE
```

prefill.sh
```shell
#!/usr/bin/env bash
set -eo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/env.sh"

export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3

exec "$PYTHON_BIN" -m sglang.launch_server \
  --model-path "$MODEL_PATH" \
  --served-model-name "$SERVED_MODEL_NAME" \
  --disaggregation-mode prefill \
  --disaggregation-transfer-backend mooncake \
  --tp 4 \
  --dp 4 \
  --enable-dp-attention \
  --host 0.0.0.0 \
  --port 30200 \
  --trust-remote-code \
  --schedule-policy fcfs \
  --chunked-prefill-size -1 \
  --schedule-conservativeness 0.3 \
  --disable-overlap-schedule \
  --mem-fraction-static 0.8 \
  --context-length 4096 \
  --max-running-requests 8 \
  --enable-metrics \
  --enable-metrics-for-all-schedulers \
  --disaggregation-bootstrap-port 31200
```

decode.sh
```shell
#!/usr/bin/env bash
set -eo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/env.sh"

export ASCEND_RT_VISIBLE_DEVICES=4,5,6,7

exec "$PYTHON_BIN" -m sglang.launch_server \
  --model-path "$MODEL_PATH" \
  --served-model-name "$SERVED_MODEL_NAME" \
  --disaggregation-mode decode \
  --disaggregation-transfer-backend mooncake \
  --tp 4 \
  --dp 4 \
  --enable-dp-attention \
  --host 0.0.0.0 \
  --port 30210 \
  --trust-remote-code \
  --schedule-policy fcfs \
  --mem-fraction-static 0.8 \
  --context-length 4096 \
  --max-running-requests 8 \
  --enable-metrics \
  --enable-metrics-for-all-schedulers \
  --disaggregation-bootstrap-port 31200
```

router.sh
```shell
#!/usr/bin/env bash
set -eo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/env.sh"

exec "$PYTHON_BIN" -m sglang_router.launch_router \
  --pd-disaggregation \
  --policy cache_aware \
  --prefill http://127.0.0.1:30200 31200 \
  --decode http://127.0.0.1:30210 \
  --host 0.0.0.0 \
  --port 8120
```

memfabric_tent.json
```json
{
  "metadata_type": "p2p",
  "rpc_server_hostname": "172.27.7.113",
  "rpc_server_port": 0,
  "log_level": "info",
  "transports": {
    "memfabric": {"enable": true},
    "ascend_direct": {"enable": false},
    "rdma": {"enable": false},
    "tcp": {"enable": false},
    "shm": {"enable": false},
    "gds": {"enable": false},
    "hp_tcp": {"enable": false},
    "fabric": {"enable": false},
    "mnnvl": {"enable": false},
    "nvlink": {"enable": false}
  },
  "policy": [{
    "name": "default_memory",
    "segment_type": "memory",
    "transports": ["memfabric"]
  }]
}

```

# 其他
## 编译
拉代码
```
git clone https://github.com/kvcache-ai/Mooncake.git
git clone https://gitcode.com/Ascend/memfabric_hybrid.git
```
安装编译依赖
```shell
apt-get update

apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    ninja-build \
    git \
    curl \
    ca-certificates \
    pkg-config \
    patchelf \
    libyaml-cpp-dev \
    libgflags-dev \
    libgoogle-glog-dev \
    libjsoncpp-dev \
    libunwind-dev \
    libnuma-dev \
    libasio-dev \
    libboost-dev \
    libssl-dev \
    libcurl4-openssl-dev \
    libgrpc++-dev \
    libprotobuf-dev \
    protobuf-compiler-grpc \
    liburing-dev \
    libmsgpack-dev \
    libzstd-dev \
    libxxhash-dev \
    libcli11-dev \
    libibverbs-dev
```
安装很慢的话可以换华为源
```
cp /etc/apt/sources.list /etc/apt/sources.list.bak

sed -i \
  's|http://ports.ubuntu.com/ubuntu-ports/|http://repo.huaweicloud.com/ubuntu-ports/|g' \
  /etc/apt/sources.list
apt-get update
```
编译脚本build_mooncake.sh，注意MOONCAKE_DIR和MEMFABRIC_DIR是刚拉的代码，BUILD_MEMFABRIC默认为0表示不编译安装mf，为1编译安装
```
#!/usr/bin/env bash
set -eo pipefail

#只生成 whl；BUILD_MEMFABRIC=1 时先编译 MemFabric。
PYTHON_BIN="${PYTHON_BIN:-python3}"
MOONCAKE_DIR="${MOONCAKE_DIR:-/mnt/share/c00985000/code/Mooncake}"
MOONCAKE_DIR="$(cd -- "$MOONCAKE_DIR" && pwd)"
MEMFABRIC_DIR="${MEMFABRIC_DIR:-/mnt/share/c00985000/code/memfabric_hybrid}"
BUILD_MEMFABRIC="${BUILD_MEMFABRIC:-0}"
BUILD_DIR="${BUILD_DIR:-$MOONCAKE_DIR/build/memfabric-wheel}"
WHEEL_DIR="${WHEEL_DIR:-$MOONCAKE_DIR/dist}"
export CMAKE_BUILD_PARALLEL_LEVEL="${BUILD_JOBS:-16}"

PYTHON_BIN="$("$PYTHON_BIN" -c 'import sys; print(sys.executable)')"
if [[ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]]; then
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
fi
export PATH="$(dirname -- "$PYTHON_BIN"):$PATH"

# --no-build-isolation 要求构建依赖安装在同一个 Python 环境中。
case "${INSTALL_DEPS:-1}" in
  1)
    "$PYTHON_BIN" -m pip install \
      'scikit-build-core>=1.0' 'pybind11>=2.13' 'numpy>=1.24' \
      'setuptools>=61' 'pip>=23' wheel
    ;;
  0) ;;
  *) echo "INSTALL_DEPS must be 0 or 1" >&2; exit 2 ;;
esac
if ! "$PYTHON_BIN" -c 'import scikit_build_core.build, pybind11, numpy'; then
  echo "Python build dependencies are unavailable in $PYTHON_BIN." >&2
  echo "Run this script with INSTALL_DEPS=1 to install them." >&2
  exit 1
fi


mkdir -p "$BUILD_DIR" "$WHEEL_DIR"
BUILD_DIR="$(cd -- "$BUILD_DIR" && pwd)"
WHEEL_DIR="$(cd -- "$WHEEL_DIR" && pwd)"

if [[ "$BUILD_MEMFABRIC" == 1 ]]; then
  if [[ ! -f "$MEMFABRIC_DIR/script/build_and_pack_run.sh" ]]; then
    echo "MemFabric build script not found: $MEMFABRIC_DIR/script/build_and_pack_run.sh" >&2
    exit 1
  fi
  (
    # MemFabric 使用 python3 和 PYTHON_HOME，统一到 Mooncake 选择的 Python。
    unset multiple_python
    export PYTHON_HOME="$("$PYTHON_BIN" -c 'import sys; print(sys.prefix)')"
    export PATH="$PYTHON_HOME/bin:$PATH"
    export MF_BUILD_JOBS="${BUILD_JOBS:-16}"
    bash "$MEMFABRIC_DIR/script/build_and_pack_run.sh" \
      --build_mode RELEASE --build_open_abi OFF --build_python ON --xpu_type NPU \
      --build_hcom OFF --build_hcom_rdma ON --build_etcd_backend OFF
  )
  cp "$MEMFABRIC_DIR"/output/memfabric_hybrid/wheel/memfabric_hybrid-*.whl "$WHEEL_DIR/"
  "$PYTHON_BIN" -m pip install --no-deps --force-reinstall "$MEMFABRIC_DIR"/output/memfabric_hybrid/wheel/memfabric_hybrid-*.whl
elif [[ "$BUILD_MEMFABRIC" != 0 ]]; then
  echo "BUILD_MEMFABRIC must be 0 or 1" >&2
  exit 2
fi

# 当前适配在运行时 dlopen MemFabric，编译 Mooncake 不需要其头文件或预先安装的包。
export CMAKE_PREFIX_PATH="$("$PYTHON_BIN" -m pybind11 --cmakedir)${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"

# 优先复用现有 YLT，缺失时下载 Mooncake 当前基线使用的依赖版本。
YLT_VERSION=7801bc9ad9021781f15217552214e325a1cf7373
YLT_SOURCE_DIR="${YLT_SOURCE_DIR:-$MOONCAKE_DIR/extern/yalantinglibs}"
if [[ ! -f "$YLT_SOURCE_DIR/CMakeLists.txt" ]]; then
  YLT_SOURCE_DIR="$BUILD_DIR/thirdparty/yalantinglibs-$YLT_VERSION"
  if [[ ! -f "$YLT_SOURCE_DIR/CMakeLists.txt" ]]; then
    mkdir -p "$YLT_SOURCE_DIR"
    curl -k --fail --location --retry 3 \
      "https://codeload.github.com/alibaba/yalantinglibs/tar.gz/$YLT_VERSION" \
      | tar xz --strip-components=1 -C "$YLT_SOURCE_DIR"
  fi
fi

YLT_SOURCE_DIR="$(cd -- "$YLT_SOURCE_DIR" && pwd)"
cd "$MOONCAKE_DIR"
"$PYTHON_BIN" -m pip wheel . --no-deps --no-build-isolation --verbose \
  --wheel-dir "$WHEEL_DIR" -Cbuild-dir="$BUILD_DIR" \
  -Ccmake.define.FETCHCONTENT_SOURCE_DIR_YALANTINGLIBS="$YLT_SOURCE_DIR" \
  -Ccmake.define.WITH_STORE=ON -Ccmake.define.USE_TENT=ON -Ccmake.define.USE_MEMFABRIC=ON \
  -Ccmake.define.USE_CUDA=OFF -Ccmake.define.USE_ASCEND=OFF -Ccmake.define.USE_ASCEND_DIRECT=OFF \
  -Ccmake.define.WITH_STORE_RUST=OFF -Ccmake.define.WITH_STORE_RS=OFF -Ccmake.define.WITH_STORE_GO=OFF \
  -Ccmake.define.BUILD_SHARED_LIBS=ON -Ccmake.define.BUILD_UNIT_TESTS=OFF \
  -Ccmake.define.BUILD_EXAMPLES=OFF -Ccmake.define.BUILD_BENCHMARK=OFF \
  -Ccmake.define.ENABLE_DEBUG_SYMBOLS=OFF

printf '\nWheel 输出目录：%s\n' "$WHEEL_DIR"
ls -lh "$WHEEL_DIR"/*.whl
```
```
bash build_mooncake.sh
```
安装mooncake whl，路径在Mooncake/dist下面
```
pip install /mnt/share/c00985000/code/Mooncake/dist/mooncake_transfer_engine-0.3.12.post1-cp312-cp312-linux_aarch64.whl --force --no-deps
```