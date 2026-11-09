# 原始 - 四机PD分离‐PCP‐A5
```
#!/bin/bash
# GLM-5.2-W8A8C8-mxfp8 A5 2p2d launcher (prefill 走 PCP; 环境变量用 A5 原版)
#   prefill (2p): 141.61.94.99 / 141.61.94.103   tp4 x cp4 x pp4 (interleave PCP)
#   decode  (2d): 141.61.94.107 / 141.61.94.111   tp16 x dp4 (dp-attention)

# ===== Cleanup =====
unset https_proxy http_proxy HTTPS_PROXY HTTP_PROXY ASCEND_LAUNCH_BLOCKING
pkill -9 python 2>/dev/null || true
pkill -9 sglang 2>/dev/null || true
pkill -9 VLLM   2>/dev/null || true

source /usr/local/memfabric_hybrid/set_env.sh

# ===== Environment (A5 原版) =====
export HCCL_CONNECT_TIMEOUT=300
export HCCL_EXEC_TIMEOUT=68
export HCCL_OP_EXPANSION_MODE=AIV
export ACL_DEVICE_SYNC_TIMEOUT=60
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export MF_HYBM_USE_VMM_SEGMENT=1
export STREAMS_PER_DEVICE=32
export ASCEND_USE_FIA=1
export SGLANG_NPU_USE_MLAPO=1
export TRANSFORMERS_VERBOSITY=error
export HCCL_HOST_SOCKET_PORT_RANGE=auto
export GLOO_SOCKET_IFNAME=data0.173
unset HCCL_IF_IP 2>/dev/null || true
unset HCCL_SOCKET_FAMILY 2>/dev/null || true
unset RANK_TABLE_FILE 2>/dev/null || true

# PCP 必需(非 A3 调参, 缺了 P->D 的 KV 传输会失败): P 有 CP、D 无 CP
export SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER=1

# ===== Model Config =====
MODEL_PATH=/mnt/share/w00936111/GLM-5.2-W8A8C8-mxfp8
SERVED_MODEL_NAME=glm52

export ASCEND_MF_TRANSFER_PROTOCOL="device_urma"

# ===== Cluster Config =====
P_IPS=("141.61.94.99" "141.61.94.103")
P_IFS=("enp35s0f2" "enp35s0f2")
D_IPS=("141.61.94.107" "141.61.94.111")
D_IFS=("enp35s0f2" "enp35s0f2")
P_NNODES=${#P_IPS[@]}
D_NNODES=${#D_IPS[@]}

# P: tp4 x cp4 x pp4 = 64 ranks / 16 NPU(PCP 模式)
P_TP_SIZE=4
P_CP_SIZE=4
P_PP_SIZE=4
# D: tp16 x dp4(dp-attention, 无 dcp)
D_TP_SIZE=16
D_DP_SIZE=16

P_MASTER="${P_IPS[0]}"
D_MASTER="${D_IPS[0]}"
P_DIST_INIT="${P_MASTER}:5567"
D_DIST_INIT="${D_MASTER}:5569"

export ASCEND_MF_STORE_URL="tcp://141.61.94.99:31001"
export ASCEND_MF_LOG_LEVEL=2

LOCAL_HOST1=$(hostname -I | awk '{print $1}')
LOCAL_HOST2=$(hostname -I | awk '{print $2}')

# ===== Prefill (2p) =====
for i in "${!P_IPS[@]}"; do
  if [[ "$LOCAL_HOST1" == "${P_IPS[$i]}" || "$LOCAL_HOST2" == "${P_IPS[$i]}" ]]; then
    export HCCL_SOCKET_IFNAME="${P_IFS[$i]}"
    export DEEPEP_HCCL_BUFFSIZE=2500          # A5 原值
    export SGLANG_PP_OUTPUT_VIA_CPU=1
    echo "========================================"
    echo "Launching GLM5.2 Prefill node ${i}  (PCP tp4xcp4xpp4 interleave)"
    echo "node-rank=${i} dist-init=${P_DIST_INIT} tp=${P_TP_SIZE} cp=${P_CP_SIZE} pp=${P_PP_SIZE}"
    echo "========================================"

    python3 -m sglang.launch_server \
      --model-path ${MODEL_PATH} \
      --served-model-name "${SERVED_MODEL_NAME}" \
      --reasoning-parser glm45 \
      --tool-call-parser glm47 \
      --host ${P_IPS[$i]} \
      --port 8000 \
      --nnodes ${P_NNODES} \
      --node-rank ${i} \
      --dist-init-addr ${P_DIST_INIT} \
      --tp-size ${P_TP_SIZE} \
      --attn-cp-size ${P_CP_SIZE} \
      --enable-prefill-cp \
      --cp-strategy interleave \
      --pp-size ${P_PP_SIZE} \
      --load-balance-method round_robin \
      --disaggregation-mode prefill \
      --disaggregation-transfer-backend ascend \
      --disaggregation-bootstrap-port 8995 \
      --trust-remote-code \
      --attention-backend ascend \
      --device npu \
      --watchdog-timeout 9000 \
      --max-running-requests 64 \
      --mem-fraction-static 0.88 \
      --quantization modelslim \
      --max-prefill-tokens 180000 \
      --chunked-prefill-size 4096 \
      --disable-shared-experts-fusion \
      --moe-dense-tp 1 \
      --moe-a2a-backend deepep \
      --deepep-mode normal \
      --disable-cuda-graph \
      --dtype bfloat16 \
      --speculative-algorithm NEXTN \
      --speculative-num-steps 1 \
      --speculative-eagle-topk 1 \
      --speculative-num-draft-tokens 2 \
      --enable-metrics
    exit 1
  fi
done

# ===== Decode (2d) =====
for i in "${!D_IPS[@]}"; do
  if [[ "$LOCAL_HOST1" == "${D_IPS[$i]}" || "$LOCAL_HOST2" == "${D_IPS[$i]}" ]]; then
    export HCCL_SOCKET_IFNAME="${D_IFS[$i]}"
    export DEEPEP_HCCL_BUFFSIZE=400          # A5 原值
    export SGLANG_ENABLE_SPEC_V2=1
    export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1
    export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=32
    echo "========================================"
    echo "Launching GLM5.2 Decode node ${i}"
    echo "node-rank=${i} dist-init=${D_DIST_INIT} tp=${D_TP_SIZE} dp=${D_DP_SIZE}"
    echo "========================================"

    python3 -m sglang.launch_server \
      --model-path ${MODEL_PATH} \
      --served-model-name "${SERVED_MODEL_NAME}" \
      --reasoning-parser glm45 \
      --tool-call-parser glm47 \
      --host ${D_IPS[$i]} \
      --port 8000 \
      --nnodes ${D_NNODES} \
      --node-rank ${i} \
      --dist-init-addr ${D_DIST_INIT} \
      --tp-size ${D_TP_SIZE} \
      --dp-size ${D_DP_SIZE} \
      --enable-dp-attention \
      --enable-dp-lm-head \
      --load-balance-method round_robin \
      --disaggregation-mode decode \
      --disaggregation-transfer-backend ascend \
      --trust-remote-code \
      --attention-backend ascend \
      --device npu \
      --watchdog-timeout 9000 \
      --max-running-requests 128 \
      --mem-fraction-static 0.88 \
      --quantization modelslim \
      --moe-a2a-backend deepep \
      --deepep-mode low_latency \
      --cuda-graph-max-bs-decode 8 \
      --tokenizer-worker-num 16 \
      --speculative-algorithm NEXTN \
      --speculative-num-steps 3 \
      --speculative-eagle-topk 1 \
      --speculative-num-draft-tokens 4 \
      --dtype bfloat16 \
      --context-length 220000 \
      --disable-shared-experts-fusion \
      --enable-metrics
    exit 1
  fi
done

echo "ERROR: local IPs [${LOCAL_HOST1} ${LOCAL_HOST2}] not found in P_IPS=[${P_IPS[*]}] or D_IPS=[${D_IPS[*]}]"
exit 1

# ===== Router (在任一 P 节点上执行) =====
# python -m sglang_router.launch_router \
#     --pd-disaggregation --policy cache_aware \
#     --prefill http://141.61.94.99:8000/ 8995 \
#     --decode http://141.61.94.107:8000/ \
#     --host 141.61.94.99 --port 6611
```
