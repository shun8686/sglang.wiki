# prefill
```
#!/bin/bash

# export PYTHONPATH=/home/d00662834/sgl-project/sglang/python:$PYTHONPATH

MODEL_PATH=/home/weights/Qwen3.6-35B-A3B

P_IP='61.47.19.69'

export ASCEND_RT_VISIBLE_DEVICES=10,11

unset http_proxy
unset https_proxy
unset HTTP_PROXY
unset HTTPS_PROXY
unset ASCEND_LAUNCH_BLOCKING

# ====== Mooncake + TENT + MemFabric ======
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
MOONCAKE_PACKAGE_DIR="$(python3 -c 'import pathlib,mooncake; print(pathlib.Path(mooncake.__file__).parent)' | tail -1)"
MEMFABRIC_PACKAGE_DIR="$(python3 -c 'import pathlib,memfabric_hybrid; print(pathlib.Path(memfabric_hybrid.__file__).parent)' | tail -1)"
export LD_LIBRARY_PATH="$MEMFABRIC_PACKAGE_DIR/lib:$MOONCAKE_PACKAGE_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MF_PROTOCOL=device_sdma
export MC_USE_TENT=1
export MC_TENT_CONF="$ROOT/memfabric_tent.json"
export ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE=true
# ====== Mooncake + TENT + MemFabric ======


echo performance | tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
sysctl -w vm.swappiness=0
sysctl -w kernel.numa_balancing=0
sysctl -w kernel.sched_migration_cost_ns=50000

unset https_proxy
unset http_proxy
unset HTTPS_PROXY
unset HTTP_PROXY
unset ASCEND_LAUNCH_BLOCKING

source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh

export ASCEND_USE_FIA=1
export HCCL_OP_EXPANSION_MODE=AIV
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1
export SGLANG_PREFILL_DELAYER_MAX_DELAY_PASSES=30
export SGLANG_SET_CPU_AFFINITY=1
export STREAMS_PER_DEVICE=32

export GLOO_SOCKET_IFNAME=lo
export HCCL_SOCKET_IFNAME=lo

python3 -m sglang.launch_server \
    --model-path $MODEL_PATH \
    --host 0.0.0.0 --port 30000 \
    --tp-size 2 \
    --attention-backend ascend \
    --device npu \
    --chunked-prefill-size 16384 \
    --max-prefill-tokens 65536 \
    --trust-remote-code \
    --enable-prefill-delayer \
    --mamba-radix-cache-strategy extra_buffer \
    --max-running-requests 103 \
    --max-mamba-cache-size 85 \
    --mem-fraction-static 0.85 \
    --cuda-graph-bs-decode 2 4 8 16 32 48 64 80 96 103 \
    --enable-multimodal \
    --mm-attention-backend ascend_attn \
    --dtype bfloat16 \
    --mamba-ssm-dtype bfloat16 \
    --disaggregation-mode prefill \
    --disaggregation-transfer-backend mooncake \
    --disaggregation-bootstrap-port 8998 \
    --reasoning-parser qwen3 \
    --tool-call-parser qwen3_coder \
    --speculative-algorithm NEXTN \
    --speculative-num-steps 3 \
    --speculative-eagle-topk 1 \
    --speculative-num-draft-tokens 4

```

# decode
```
#!/bin/bash

#export PYTHONPATH=/home/d00662834/sgl-project/sglang/python:$PYTHONPATH

MODEL_PATH=/home/weights/Qwen3.6-35B-A3B

P_IP='61.47.19.69'

export ASCEND_RT_VISIBLE_DEVICES=12,13

unset http_proxy
unset https_proxy
unset HTTP_PROXY
unset HTTPS_PROXY
unset ASCEND_LAUNCH_BLOCKING

# ====== Mooncake + TENT + MemFabric ======
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
MOONCAKE_PACKAGE_DIR="$(python3 -c 'import pathlib,mooncake; print(pathlib.Path(mooncake.__file__).parent)' | tail -1)"
MEMFABRIC_PACKAGE_DIR="$(python3 -c 'import pathlib,memfabric_hybrid; print(pathlib.Path(memfabric_hybrid.__file__).parent)' | tail -1)"
export LD_LIBRARY_PATH="$MEMFABRIC_PACKAGE_DIR/lib:$MOONCAKE_PACKAGE_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MF_PROTOCOL=device_sdma
export MC_USE_TENT=1
export MC_TENT_CONF="$ROOT/memfabric_tent.json"
export ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE=true
# ====== Mooncake + TENT + MemFabric ======


echo performance | tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
sysctl -w vm.swappiness=0
sysctl -w kernel.numa_balancing=0
sysctl -w kernel.sched_migration_cost_ns=50000

unset https_proxy
unset http_proxy
unset HTTPS_PROXY
unset HTTP_PROXY
unset ASCEND_LAUNCH_BLOCKING

source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh

export ASCEND_USE_FIA=1
export HCCL_OP_EXPANSION_MODE=AIV
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1
export SGLANG_PREFILL_DELAYER_MAX_DELAY_PASSES=30
export SGLANG_SET_CPU_AFFINITY=1
export STREAMS_PER_DEVICE=32

export GLOO_SOCKET_IFNAME=lo
export HCCL_SOCKET_IFNAME=lo

python3 -m sglang.launch_server \
    --model-path $MODEL_PATH \
    --host 0.0.0.0 --port 30010 \
    --tp-size 2 \
    --attention-backend ascend \
    --device npu \
    --chunked-prefill-size 16384 \
    --max-prefill-tokens 65536 \
    --trust-remote-code \
    --enable-prefill-delayer \
    --mamba-radix-cache-strategy extra_buffer \
    --max-running-requests 103 \
    --max-mamba-cache-size 85 \
    --mem-fraction-static 0.85 \
    --cuda-graph-bs-decode 2 4 8 16 32 48 64 80 96 103 \
    --enable-multimodal \
    --mm-attention-backend ascend_attn \
    --dtype bfloat16 \
    --mamba-ssm-dtype bfloat16 \
    --disaggregation-mode decode \
    --disaggregation-transfer-backend mooncake \
    --speculative-algorithm NEXTN \
    --speculative-num-steps 3 \
    --speculative-eagle-topk 1 \
    --speculative-num-draft-tokens 4 \
    --reasoning-parser qwen3 \
    --tool-call-parser qwen3_coder
```

# router
```
#!/bin/bash

#export PYTHONPATH=/home/d00662834/sgl-project/sglang/python:$PYTHONPATH

unset http_proxy
unset https_proxy
unset HTTP_PROXY
unset HTTPS_PROXY
clear
unset no_proxy

python -m sglang_router.launch_router \
     --pd-disaggregation --policy cache_aware \
     --prefill http://61.47.19.69:30000 8998 \
     --decode http://61.47.19.69:30010 \
     --host 0.0.0.0 --port 6699

```