# A5 - 开启L3 hicache
```shell
#!/bin/bash

# export PYTHONPATH=/mnt/share/l00850654/code/sglang/python:$PYTHONPATH

# ===== Cleanup =====
unset https_proxy http_proxy HTTPS_PROXY HTTP_PROXY ASCEND_LAUNCH_BLOCKING

#pkill -9 python  2>/dev/null || true
pkill -9 sglang 2>/dev/null || true
pkill -9 VLLM   2>/dev/null || true


# ===== Environment =====
echo performance | tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
sysctl -w vm.swappiness=0
sysctl -w kernel.numa_balancing=0
source /usr/local/Ascend/ascend-toolkit/latest/opp/vendors/customize/bin/set_env.bash
source /usr/local/Ascend/ascend-toolkit/latest/opp/vendors/custom_transformer/bin/set_env.bash
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
#source /usr/local/memfabric_hybrid/set_env.sh

export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export STREAMS_PER_DEVICE=32
export SGLANG_SET_CPU_AFFINITY=1

# skip gpu branch
export SGLANG_OPT_USE_OVERLAP_STORE_CACHE=False
export FORCE_DRAFT_MODEL_NON_QUANT=1
export SGLANG_DSV4_FP4_EXPERTS=True
export SGLANG_OPT_FUSE_WQA_WKV=0
export SGLANG_OPT_BF16_FP32_GEMM_ALGO=torch
export SGLANG_OPT_USE_FUSED_HASH_TOPK=False
export SGLANG_OPT_USE_TILELANG_MHC_PRE=False
export SGLANG_OPT_DEEPGEMM_HC_PRENORM=False
export SGLANG_OPT_USE_TILELANG_MHC_POST=False
export SGLANG_OPT_FP8_WO_A_GEMM=False

export MF_HYBM_USE_VMM_SEGMENT=1
export ASCEND_MF_TRANSFER_PROTOCOL="device_urma"

# [cp]
export SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER=1

unset HCCL_IF_IP 2>/dev/null || true
unset HCCL_SOCKET_FAMILY 2>/dev/null || true
unset RANK_TABLE_FILE 2>/dev/null || true

# ===== Model Config =====
MODEL_PATH=/mnt/share/weight/DeepSeek-V4-Flash-0731
SERVED_MODEL_NAME=dsv4

# ===== Cluster Config ===========================================
# 每组 2 节点, 每节点 8 NPU => 16 NPU / 组
# 并行策略: DP4 x TP4 = 16 (attention/dense), EP16 (MoE all-to-all)
# ================================================================

export HCCL_HOST_SOCKET_PORT_RANGE=auto
export GLOO_SOCKET_IFNAME=data0.173

# Prefill 节点
P_IPS=(
  "141.61.94.103"
)
P_IFS=(
  "enp35s0f2"
)

# Decode 节点
D_IPS=(
  "141.61.94.107"
)
D_IFS=(
  "enp35s0f2"
)

NUM_NPUS_PER_NODE=8

P_NNODES=${#P_IPS[@]}
D_NNODES=${#D_IPS[@]}

# 并行度 (enable-dp-attention 模式下总NPU = TP_SIZE):
#   P: TP = P_NNODES * 8 = 16, DP4  => DP4TP16, EP16
#   D: TP = D_NNODES * 8 = 16, DP4  => DP4TP16, EP16
P_TP_SIZE=$(( P_NNODES * NUM_NPUS_PER_NODE ))
D_TP_SIZE=$(( D_NNODES * NUM_NPUS_PER_NODE ))
P_DP_SIZE=4
D_DP_SIZE=4
# ================================================================

P_MASTER="${P_IPS[0]}"
D_MASTER="${D_IPS[0]}"
P_DIST_INIT="${P_MASTER}:5567"
D_DIST_INIT="${D_MASTER}:5569"

#--enable-prefill-cp --cp-strategy interleave \
export ASCEND_MF_STORE_URL="tcp://${P_MASTER}:31001"

# export ASCEND_MF_LOG_LEVEL=2
# ===== Auto-detect node by matching local IPs ==================
LOCAL_HOST1=$(hostname -I | awk '{print $1}')
LOCAL_HOST2=$(hostname -I | awk '{print $2}')

# ===== Launch Prefill nodes ====================================
for i in "${!P_IPS[@]}"; do
  if [[ "$LOCAL_HOST1" == "${P_IPS[$i]}" || "$LOCAL_HOST2" == "${P_IPS[$i]}" ]]; then
    export HCCL_SOCKET_IFNAME="${P_IFS[$i]}"
    export DEEPEP_HCCL_BUFFSIZE=2600
    export DEEPEP_NORMAL_LONG_SEQ_ROUND=8
    export DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=2048
    export DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ=1
    # [Prefill Delay]
    #export SGLANG_SCHEDULER_DECREASE_PREFILL_IDLE=1
    #export SGLANG_PREFILL_DELAYER_MAX_DELAY_PASSES=200
    export SGLANG_ENABLE_WAR_BARRIER=1
    export SGLANG_FORCE_COARSE_WAR_BARRIER=1
    echo "========================================"
    echo "Launching Prefill node ${i}"
    echo "node-rank       : ${i}"
    echo "local IPs       : ${LOCAL_HOST1} ${LOCAL_HOST2}"
    echo "dist-init-addr  : ${P_DIST_INIT}"
    echo "nnodes          : ${P_NNODES}"
    echo "tp-size         : ${P_TP_SIZE}"
    echo "dp-size         : ${P_DP_SIZE}"
    echo "HCCL interface  : ${HCCL_SOCKET_IFNAME}"
    echo "GLOO interface  : ${GLOO_SOCKET_IFNAME}"
    echo "boostrap        : $((8998+$i))"
    echo "========================================"

    python3 -m sglang.launch_server \
      --model-path ${MODEL_PATH} \
      --served-model-name "${SERVED_MODEL_NAME}" \
      --host 0.0.0.0 \
      --port 30000 \
      --nnodes ${P_NNODES} \
      --node-rank ${i} \
      --dist-init-addr ${P_DIST_INIT} \
      --tp-size 8 \
      --dp 4 \
      --enable-dp-attention \
      --enable-dp-lm-head \
      --load-balance-method round_robin \
      --disaggregation-mode prefill \
      --disaggregation-transfer-backend ascend \
      --disaggregation-bootstrap-port 8998 \
      --trust-remote-code \
      --attention-backend ascend \
      --tokenizer-worker-num 16 \
      --device npu \
      --watchdog-timeout 9000 \
      --max-running-requests 64 \
      --mem-fraction-static 0.72 \
      --quantization fp8 \
      --max-total-tokens 140000 \
      --max-prefill-tokens 70000 \
      --chunked-prefill-size 65536 \
      --kv-cache-dtype "fp8_e4m3" \
      --moe-a2a-backend deepep \
      --deepep-mode auto \
      --disable-cuda-graph \
      --enable-prefill-cp --cp-strategy interleave \
      --enable-metrics \
      --enable-hierarchical-cache \
      --hicache-io-backend kernel_ascend \
      --enable-cache-report \
      --hicache-ratio 2 \
      --hicache-write-policy write_through \
      --hicache-storage-backend npu_memcache \
      --hicache-storage-backend-extra-config '{"meta_service_url":"tcp://141.61.94.103:5007", "config_store_url":"tcp://141.61.94.103:6007", "log_level":"info", "world_size":16, "protocol": "device_urma", "dram_size": "10GB"}' \
      2>&1 | tee sglang_server_prefil$(date +%Y%m%d_%H%M%S).log
    exit 1
  fi
done


# ===== Launch Decode nodes =====================================
for i in "${!D_IPS[@]}"; do
  if [[ "$LOCAL_HOST1" == "${D_IPS[$i]}" || "$LOCAL_HOST2" == "${D_IPS[$i]}" ]]; then
    export HCCL_SOCKET_IFNAME="${D_IFS[$i]}"
    export DEEPEP_HCCL_BUFFSIZE=1200
    # [MTP]
    export SGLANG_ENABLE_SPEC_V2=1
    export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1
    #export SGLANG_SIMULATE_ACC_LEN=2.5
    #export SGLANG_SIMULATE_ACC_METHOD="multinomial"
    #export SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS=1
    export SGLANG_NPU_USE_MULTI_STREAM=1

    echo "========================================"
    echo "Launching Decode node ${i}"
    echo "node-rank       : ${i}"
    echo "local IPs       : ${LOCAL_HOST1} ${LOCAL_HOST2}"
    echo "dist-init-addr  : ${D_DIST_INIT}"
    echo "nnodes          : ${D_NNODES}"
    echo "tp-size         : ${D_TP_SIZE}"
    echo "dp-size         : ${D_DP_SIZE}"
    echo "HCCL interface  : ${HCCL_SOCKET_IFNAME}"
    echo "GLOO interface  : ${GLOO_SOCKET_IFNAME}"
    echo "========================================"

    python3 -m sglang.launch_server \
      --model-path ${MODEL_PATH} \
      --served-model-name "${SERVED_MODEL_NAME}" \
      --host 0.0.0.0 \
      --port 30000 \
      --nnodes ${D_NNODES} \
      --node-rank ${i} \
      --dist-init-addr ${D_DIST_INIT} \
      --tp-size 8 \
      --dp 8 \
      --enable-dp-attention \
      --enable-dp-lm-head \
      --load-balance-method round_robin \
      --disaggregation-mode decode \
      --disaggregation-transfer-backend ascend \
      --trust-remote-code \
      --attention-backend ascend \
      --device npu \
      --watchdog-timeout 9000 \
      --max-running-requests 64 \
      --mem-fraction-static 0.75 \
      --quantization fp8 \
      --max-prefill-tokens 20000 \
      --chunked-prefill-size 16384 \
      --kv-cache-dtype "fp8_e4m3" \
      --moe-a2a-backend deepep \
      --deepep-mode auto \
      --cuda-graph-bs-decode 1 2 4 16 \
      --tokenizer-worker-num 8 \
      --enable-metrics \
      2>&1 | tee sglang_server_decode$(date +%Y%m%d_%H%M%S).log
    exit 1
  fi
done

echo "ERROR: local IPs [${LOCAL_HOST1} ${LOCAL_HOST2}] not found in P_IPS=[${P_IPS[*]}] or D_IPS=[${D_IPS[*]}]"
exit 1

# # ===== Router (在独立节点或任一 P/D 节点上手动执行) ============
# python -m sglang_router.launch_router \
#     --pd-disaggregation --policy cache_aware \
#     --prefill http://141.61.94.103:30000 \
#     --decode http://141.61.94.107:30000 \
#     --host 141.61.94.103 --port 6699


```
# A5 - KV Transfer使用Mooncake
```shell
#!/bin/bash

# ===== Cleanup =====
unset https_proxy http_proxy HTTPS_PROXY HTTP_PROXY ASCEND_LAUNCH_BLOCKING

#pkill -9 python  2>/dev/null || true
#pkill -9 sglang 2>/dev/null || true
#pkill -9 VLLM   2>/dev/null || true


# ===== Environment =====
echo performance | tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
sysctl -w vm.swappiness=0
sysctl -w kernel.numa_balancing=0
source /usr/local/Ascend/ascend-toolkit/latest/opp/vendors/customize/bin/set_env.bash
source /usr/local/Ascend/ascend-toolkit/latest/opp/vendors/custom_transformer/bin/set_env.bash
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
#source /usr/local/memfabric_hybrid/set_env.sh

# ===== Environment =====
#export PYTHONPATH=/mnt/share/w00889861/sglang/python:$PYTHONPATH

export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export STREAMS_PER_DEVICE=32
export SGLANG_SET_CPU_AFFINITY=1

# skip gpu branch
export SGLANG_OPT_USE_OVERLAP_STORE_CACHE=False
export FORCE_DRAFT_MODEL_NON_QUANT=1
export SGLANG_DSV4_FP4_EXPERTS=True
export SGLANG_OPT_FUSE_WQA_WKV=0
export SGLANG_OPT_BF16_FP32_GEMM_ALGO=torch
export SGLANG_OPT_USE_FUSED_HASH_TOPK=False
export SGLANG_OPT_USE_TILELANG_MHC_PRE=False
export SGLANG_OPT_DEEPGEMM_HC_PRENORM=False
export SGLANG_OPT_USE_TILELANG_MHC_POST=False
export SGLANG_OPT_FP8_WO_A_GEMM=False


# export HCCL_CONNECT_TIMEOUT=300
# export HCCL_EXEC_TIMEOUT=68
# export HCCL_OP_EXPANSION_MODE=AIV
# export ACL_DEVICE_SYNC_TIMEOUT=60

#export MF_HYBM_USE_VMM_SEGMENT=1
#export ASCEND_MF_TRANSFER_PROTOCOL="device_urma"

# [cp]
export SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER=1

unset HCCL_IF_IP 2>/dev/null || true
unset HCCL_SOCKET_FAMILY 2>/dev/null || true
unset RANK_TABLE_FILE 2>/dev/null || true

# ===== Model Config =====
MODEL_PATH=/mnt/share/weight/DeepSeek-V4-Flash-0731
SERVED_MODEL_NAME=dsv4

# ===== Cluster Config ===========================================
# 每组 2 节点, 每节点 8 NPU => 16 NPU / 组
# 并行策略: DP4 x TP4 = 16 (attention/dense), EP16 (MoE all-to-all)
# ================================================================

export HCCL_HOST_SOCKET_PORT_RANGE=auto
export GLOO_SOCKET_IFNAME=data0.3001

# Prefill 节点 (2 nodes)
P_IPS=(
  "141.61.81.110"
)
P_IFS=(
  "enp34s0f1"
)

# Decode 节点 (2 nodes)
D_IPS=(
  "141.61.81.109"
)
D_IFS=(
  "enp34s0f1"
)

NUM_NPUS_PER_NODE=8

P_NNODES=${#P_IPS[@]}
D_NNODES=${#D_IPS[@]}

# 并行度 (enable-dp-attention 模式下总NPU = TP_SIZE):
#   P: TP = P_NNODES * 8 = 16, DP4  => DP4TP16, EP16
#   D: TP = D_NNODES * 8 = 16, DP4  => DP4TP16, EP16
P_TP_SIZE=$(( P_NNODES * NUM_NPUS_PER_NODE ))
D_TP_SIZE=$(( D_NNODES * NUM_NPUS_PER_NODE ))
P_DP_SIZE=4
D_DP_SIZE=4
# ================================================================

P_MASTER="${P_IPS[0]}"
D_MASTER="${D_IPS[0]}"
P_DIST_INIT="${P_MASTER}:5567"
D_DIST_INIT="${D_MASTER}:5569"

#--enable-prefill-cp --cp-strategy interleave \
#export ASCEND_MF_STORE_URL="tcp://141.61.81.110:31001"
# export ASCEND_MF_LOG_LEVEL=2
# ===== Auto-detect node by matching local IPs ==================
LOCAL_HOST1=$(hostname -I | awk '{print $1}')
LOCAL_HOST2=$(hostname -I | awk '{print $2}')

# ====== Mooncake + TENT + MemFabric ======
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
MOONCAKE_PACKAGE_DIR="$(python3 -c 'import pathlib,mooncake; print(pathlib.Path(mooncake.__file__).parent)' | tail -1)"
MEMFABRIC_PACKAGE_DIR="$(python3 -c 'import pathlib,memfabric_hybrid; print(pathlib.Path(memfabric_hybrid.__file__).parent)' | tail -1)"
export LD_LIBRARY_PATH="$MEMFABRIC_PACKAGE_DIR/lib:$MOONCAKE_PACKAGE_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MC_USE_TENT=1
#export MC_TENT_CONF="$ROOT/memfabric_tent.json"
export MF_PROTOCOL=device_urma
export MF_TRANSFER_TIMEOUT=10000
export ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE=true
# 清理可能改变传输路径的遗留配置
unset MC_FORCE_TCP MF_DATA_OP_TYPE SGLANG_MF_SPLIT_PROTOCOLS

# ===== Launch Prefill nodes ====================================
for i in "${!P_IPS[@]}"; do
  if [[ "$LOCAL_HOST1" == "${P_IPS[$i]}" || "$LOCAL_HOST2" == "${P_IPS[$i]}" ]]; then

    export MC_TENT_CONF="$ROOT/memfabric_tent_${P_IPS[$i]}.json"
    echo "MC_TENT_CONF=${MC_TENT_CONF}"

    export HCCL_SOCKET_IFNAME="${P_IFS[$i]}"
    export DEEPEP_HCCL_BUFFSIZE=2600
    export DEEPEP_NORMAL_LONG_SEQ_ROUND=8
    export DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=2048
    export DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ=1
    # [Prefill Delay]
    #export SGLANG_SCHEDULER_DECREASE_PREFILL_IDLE=1
    #export SGLANG_PREFILL_DELAYER_MAX_DELAY_PASSES=200
    export SGLANG_ENABLE_WAR_BARRIER=1
    export SGLANG_FORCE_COARSE_WAR_BARRIER=1
    echo "========================================"
    echo "Launching Prefill node ${i}"
    echo "node-rank       : ${i}"
    echo "local IPs       : ${LOCAL_HOST1} ${LOCAL_HOST2}"
    echo "dist-init-addr  : ${P_DIST_INIT}"
    echo "nnodes          : ${P_NNODES}"
    echo "tp-size         : ${P_TP_SIZE}"
    echo "dp-size         : ${P_DP_SIZE}"
    echo "HCCL interface  : ${HCCL_SOCKET_IFNAME}"
    echo "GLOO interface  : ${GLOO_SOCKET_IFNAME}"
    echo "boostrap        : $((8998+$i))"
    echo "========================================"

    python3 -m sglang.launch_server \
      --model-path ${MODEL_PATH} \
      --served-model-name "${SERVED_MODEL_NAME}" \
      --host 0.0.0.0 \
      --port 30000 \
      --nnodes ${P_NNODES} \
      --node-rank ${i} \
      --dist-init-addr ${P_DIST_INIT} \
      --tp-size 4 \
      --dp 4 \
      --pp-size 2\
      --enable-dp-attention \
      --enable-dp-lm-head \
      --load-balance-method round_robin \
      --disaggregation-mode prefill \
      --disaggregation-transfer-backend mooncake \
      --disaggregation-bootstrap-port 8998 \
      --trust-remote-code \
      --attention-backend ascend \
      --tokenizer-worker-num 16 \
      --device npu \
      --watchdog-timeout 9000 \
      --max-running-requests 64 \
      --mem-fraction-static 0.79 \
      --quantization fp8 \
      --max-prefill-tokens 70000 \
      --chunked-prefill-size 65536 \
      --kv-cache-dtype "fp8_e4m3" \
      --moe-a2a-backend deepep \
      --deepep-mode auto \
      --disable-cuda-graph \
      --enable-prefill-cp --cp-strategy interleave \
      --enable-metrics \
      2>&1 | tee sglang_server_prefil$(date +%Y%m%d_%H%M%S).log
    exit 1
  fi
done


# ===== Launch Decode nodes =====================================
for i in "${!D_IPS[@]}"; do
  if [[ "$LOCAL_HOST1" == "${D_IPS[$i]}" || "$LOCAL_HOST2" == "${D_IPS[$i]}" ]]; then

    export MC_TENT_CONF="$ROOT/memfabric_tent_${D_IPS[$i]}.json"
    echo "MC_TENT_CONF=${MC_TENT_CONF}"

    export HCCL_SOCKET_IFNAME="${D_IFS[$i]}"
    export DEEPEP_HCCL_BUFFSIZE=1200
    # [MTP]
    export SGLANG_ENABLE_SPEC_V2=1
    export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1
    #export SGLANG_SIMULATE_ACC_LEN=2.5
    #export SGLANG_SIMULATE_ACC_METHOD="multinomial"
    #export SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS=1
    export SGLANG_NPU_USE_MULTI_STREAM=1

    echo "========================================"
    echo "Launching GLM5.2 Decode node ${i}"
    echo "node-rank       : ${i}"
    echo "local IPs       : ${LOCAL_HOST1} ${LOCAL_HOST2}"
    echo "dist-init-addr  : ${D_DIST_INIT}"
    echo "nnodes          : ${D_NNODES}"
    echo "tp-size         : ${D_TP_SIZE}"
    echo "dp-size         : ${D_DP_SIZE}"
    echo "HCCL interface  : ${HCCL_SOCKET_IFNAME}"
    echo "GLOO interface  : ${GLOO_SOCKET_IFNAME}"
    echo "========================================"

    python3 -m sglang.launch_server \
      --model-path ${MODEL_PATH} \
      --served-model-name "${SERVED_MODEL_NAME}" \
      --host 0.0.0.0 \
      --port 30000 \
      --nnodes ${D_NNODES} \
      --node-rank ${i} \
      --dist-init-addr ${D_DIST_INIT} \
      --tp-size 8 \
      --dp 8 \
      --enable-dp-attention \
      --enable-dp-lm-head \
      --load-balance-method round_robin \
      --disaggregation-mode decode \
      --disaggregation-transfer-backend mooncake \
      --trust-remote-code \
      --attention-backend ascend \
      --device npu \
      --watchdog-timeout 9000 \
      --max-running-requests 64 \
      --mem-fraction-static 0.75 \
      --quantization fp8 \
      --max-prefill-tokens 20000 \
      --chunked-prefill-size 16384 \
      --kv-cache-dtype "fp8_e4m3" \
      --moe-a2a-backend deepep \
      --deepep-mode auto \
      --cuda-graph-bs-decode 1 2 4 16 \
      --tokenizer-worker-num 8 \
      --enable-metrics \
      2>&1 | tee sglang_server_decode$(date +%Y%m%d_%H%M%S).log
    exit 1
  fi
done

echo "ERROR: local IPs [${LOCAL_HOST1} ${LOCAL_HOST2}] not found in P_IPS=[${P_IPS[*]}] or D_IPS=[${D_IPS[*]}]"
exit 1

# # ===== Router (在独立节点或任一 P/D 节点上手动执行) ============
# python -m sglang_router.launch_router \
#     --pd-disaggregation --policy cache_aware \
#     --prefill http://141.61.133.106:30000 \
#     --decode http://141.61.133.108:30000 \
#     --host 141.61.133.106 --port 6611

```


