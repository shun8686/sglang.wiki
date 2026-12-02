# 启动服务
```shell
#!/bin/bash

# ===== Cleanup =====
unset https_proxy http_proxy HTTPS_PROXY HTTP_PROXY ASCEND_LAUNCH_BLOCKING

pkill -9 python  2>/dev/null || true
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
source /usr/local/memfabric_hybrid/set_env.sh
source /usr/local/Ascend/ascend-toolkit/latest/vendors/dsv41a3_transformer/bin/set_env.bash
source /usr/local/Ascend/ascend-toolkit/latest/vendors/dsv41a3cmp_transformer/bin/set_env.bash
source /usr/local/Ascend/nnal/atb/set_env.sh




# ===== Environment =====
# export PYTHONPATH=/home/s00999451/dsv41/sglang/python:$PYTHONPATH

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

export SGLANG_DSV4_GRAPH_MAX_SEQ=131072
export SGLANG_DEFAULT_THINKING=1
export SGLANG_DSV4_REASONING_EFFORT=max
export SGLANG_DSV4_NATIVE_ATTN=0
# export SGLANG_DSV4_DBG_ATTN=1
export SGLANG_SHALLOW_FUSED_ROPE_FQ4=0

export SGLANG_COMPRESSOR_PREFILL_USE_TRITON=1
export SGLANG_COMPRESSOR_DECODE_USE_TRITON=1

export SGLANG_RAGGED_VERIFY_MODE=static

export SGLANG_DSPARK_NVLINK_VOCAB_GATHER=0

# export HCCL_CONNECT_TIMEOUT=300
# export HCCL_EXEC_TIMEOUT=68
# export HCCL_OP_EXPANSION_MODE=AIV
# export ACL_DEVICE_SYNC_TIMEOUT=60

#export MF_HYBM_USE_VMM_SEGMENT=1
#export ASCEND_MF_TRANSFER_PROTOCOL="device_urma"
# [DEEPEP]
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=16
export TRANSFORMERS_VERBOSITY=error

# [多机]
#export HCCL_HOST_SOCKET_PORT_RANGE=auto
#export GLOO_SOCKET_IFNAME=data0.3001

unset HCCL_IF_IP 2>/dev/null || true
unset HCCL_SOCKET_FAMILY 2>/dev/null || true
unset RANK_TABLE_FILE 2>/dev/null || true

# ===== Model Config =====
#MODEL_PATH=/mnt/share/weights/deepseekv4-flash-w8a8-mtp
export MODEL_PATH=/home/weights/DeepSeek-V4.1-Flash-1017-w4a8
SERVED_MODEL_NAME=dsv4

# ===== Cluster Config ===========================================
# 每组 2 节点, 每节点 8 NPU => 16 NPU / 组
# 并行策略: DP4 x TP4 = 16 (attention/dense), EP16 (MoE all-to-all)
# ================================================================

# Prefill 节点 (2 nodes)
P_IPS=(
  "80.5.17.37"
)
P_IFS=(
  "enx9c69d302197d"
)

# Decode 节点 (2 nodes)
D_IPS=(
  "80.5.17.39"
)
D_IFS=(
  "enp194s0f0"
)
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
MOONCAKE_PACKAGE_DIR="$(python3 -c 'import pathlib,mooncake; print(pathlib.Path(mooncake.__file__).parent)' | tail -1)"
MEMFABRIC_PACKAGE_DIR="$(python3 -c 'import pathlib,memfabric_hybrid; print(pathlib.Path(memfabric_hybrid.__file__).parent)' | tail -1)"
export LD_LIBRARY_PATH="$MEMFABRIC_PACKAGE_DIR/lib:$MOONCAKE_PACKAGE_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MF_PROTOCOL=device_sdma
export MC_USE_TENT=1
export MC_TENT_CONF="$ROOT/memfabric_tent.json"
export ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE=true

#export ASCEND_MF_STORE_URL="tcp://80.5.17.37:31001"

NUM_NPUS_PER_NODE=16

P_NNODES=${#P_IPS[@]}
D_NNODES=${#D_IPS[@]}

# 并行度 (enable-dp-attention 模式下总NPU = TP_SIZE):
#   P: TP = P_NNODES * 8 = 16, DP4  => DP4TP16, EP16
#   D: TP = D_NNODES * 8 = 16, DP4  => DP4TP16, EP16
P_TP_SIZE=$(( P_NNODES * NUM_NPUS_PER_NODE ))
D_TP_SIZE=$(( D_NNODES * NUM_NPUS_PER_NODE ))
P_DP_SIZE=8
D_DP_SIZE=8
# ================================================================

P_MASTER="${P_IPS[0]}"
D_MASTER="${D_IPS[0]}"
P_DIST_INIT="${P_MASTER}:5567"
D_DIST_INIT="${D_MASTER}:5569"

#--enable-prefill-cp --cp-strategy interleave \
# export ASCEND_MF_LOG_LEVEL=2
# ===== Auto-detect node by matching local IPs ==================
LOCAL_HOST1=$(hostname -I | awk '{print $1}')
LOCAL_HOST2=$(hostname -I | awk '{print $2}')
export SGLANG_DSPARK_NVLINK_VOCAB_GATHER=0
# ===== Launch Prefill nodes ====================================
for i in "${!P_IPS[@]}"; do
  if [[ "$LOCAL_HOST1" == "${P_IPS[$i]}" || "$LOCAL_HOST2" == "${P_IPS[$i]}" ]]; then
    export HCCL_SOCKET_IFNAME="${P_IFS[$i]}"
    export DEEPEP_HCCL_BUFFSIZE=384
    # [Prefill Delay]
    #export SGLANG_SCHEDULER_DECREASE_PREFILL_IDLE=1
    #export SGLANG_PREFILL_DELAYER_MAX_DELAY_PASSES=200
    #export LD_LIBRARY_PATH="/mnt/share/w00889861/fuseep_decode/lib:$LD_LIBRARY_PATH"
	export SGLANG_ENABLE_WAR_BARRIER=1
	export SGLANG_FORCE_COARSE_WAR_BARRIER=1
    echo "========================================"
    echo "Launching GLM5.2 Prefill node ${i}"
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
      --page-size 128 \
      --host 0.0.0.0 \
      --port 30000 \
      --nnodes ${P_NNODES} \
      --node-rank ${i} \
      --dist-init-addr ${P_DIST_INIT} \
      --tp-size 16 \
      --attn-dp-size 8 \
      --enable-dp-lm-head \
      --load-balance-method round_robin \
      --disaggregation-mode prefill \
      --disaggregation-transfer-backend mooncake \
      --disaggregation-bootstrap-port 8998 \
      --trust-remote-code \
      --attention-backend dsv4 \
      --tokenizer-worker-num 16 \
      --device npu \
      --watchdog-timeout 9000 \
      --max-running-requests 16 \
      --mem-fraction-static 0.90 \
      --kv-cache-dtype auto \
      --max-prefill-tokens 131072 \
      --chunked-prefill-size 8192 \
      --moe-a2a-backend deepep \
      --deepep-mode auto \
      --disable-prefill-cuda-graph \
      --enable-metrics \
      --language-model-only \
      --json-model-override-args '{"architectures": ["DeepseekV4ForCausalLM"], "quantization_config": null}' \
      --speculative-algorithm DSPARK \
      --speculative-draft-model-path "${MODEL_PATH}" \
      --speculative-draft-model-quantization modelslim \
      --speculative-dspark-block-size 3 \
      --enable-hierarchical-cache \
        --hicache-ratio 2 \
        --hicache-io-backend kernel_ascend \
        --hicache-mem-layout page_first \
        --hicache-write-policy write_through \
        --hicache-storage-prefetch-policy wait_complete \
        --hicache-storage-backend mooncake \
        --hicache-storage-backend-extra-config '{"master_server_address":"127.0.0.1:50193","master_metrics_port":19193,"metadata_server":"P2PHANDSHAKE","protocol":"ascend","global_segment_size":"8gb","local_hostname":"127.0.0.1","extra_backend_tag":"dsv41-a3-hicache-l3"}' \
	2>&1 | tee sglang_server_prefil_$(date +%Y%m%d_%H%M%S).log
    exit 1
  fi
done


# ===== Launch Decode nodes =====================================
for i in "${!D_IPS[@]}"; do
  if [[ "$LOCAL_HOST1" == "${D_IPS[$i]}" || "$LOCAL_HOST2" == "${D_IPS[$i]}" ]]; then
    export HCCL_SOCKET_IFNAME="${D_IFS[$i]}"
    export DEEPEP_HCCL_BUFFSIZE=256
    # [MTP]
    #export SGLANG_ENABLE_SPEC_V2=1
    #export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1
    #export SGLANG_SIMULATE_ACC_LEN=2.5
    #export SGLANG_SIMULATE_ACC_METHOD="multinomial"
    #export SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS=1
     #--deepep-mode auto \
    #export SGLANG_NPU_USE_MULTI_STREAM=1
    #export LD_LIBRARY_PATH="/mnt/share/w00889861/fuseep_decode/lib:$LD_LIBRARY_PATH"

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
      --tp-size 16 \
      --attn-dp-size 8 \
      --enable-dp-lm-head \
      --load-balance-method round_robin \
      --disaggregation-mode decode \
      --disaggregation-transfer-backend mooncake \
      --trust-remote-code \
      --attention-backend dsv4 \
      --device npu \
      --watchdog-timeout 9000 \
      --max-running-requests 32 \
      --mem-fraction-static 0.85 \
      --moe-a2a-backend deepep \
      --deepep-mode low_latency \
      --cuda-graph-bs-decode 1 2 4 8 10 12\
      --tokenizer-worker-num 8 \
      --enable-metrics \
      --language-model-only \
      --json-model-override-args '{"architectures": ["DeepseekV4ForCausalLM"], "quantization_config": null}' \
      --speculative-algorithm DSPARK \
      --speculative-draft-model-path "${MODEL_PATH}" \
      --speculative-draft-model-quantization modelslim \
      --speculative-dspark-block-size 3 \
      2>&1 | tee sglang_server_decode_$(date +%Y%m%d_%H%M%S).log
    exit 1
  fi
done

echo "ERROR: local IPs [${LOCAL_HOST1} ${LOCAL_HOST2}] not found in P_IPS=[${P_IPS[*]}] or D_IPS=[${D_IPS[*]}]"
exit 1

#--speculative-algorithm EAGLE \
#      --speculative-num-steps 2 --speculative-eagle-topk 1 --speculative-num-draft-tokens 3 \

```
# mooncake_master
```shell
mooncake_master \
    --rpc_address=0.0.0.0 \
    --rpc_port=50193 \
    --metrics_host=127.0.0.1 \
    --metrics_port=19193 \
    --eviction_high_watermark_ratio=0.95
```
# memfabric_tent.json
```shell
{
  "metadata_type": "p2p",
  "rpc_server_hostname": "80.5.17.37",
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