```shell
#!/bin/bash
# GLM-5.3-Flash-W8A8 PD separation launch script
# Prefill: 61.47.19.70 (tp=16, pp=1, cp=16)
# Decode:  61.47.19.71 (tp=16, pp=1, dp=16, NEXTN speculative)
# Usage: bash pd_w8a8c8_l2.sh [server|router]
# Start both workers before running the router on the prefill node.

export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
source "${ASCEND_HOME_PATH}/set_env.sh"

# CANN environment
source /usr/local/Ascend/cann-9.2.0/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh

MODEL_PATH=/home/weights/GLM-5.3-Flash-W8A8-0907
MODEL_NAME=GLM-NEXT

# Node IPs
PREFILL_IP='61.47.19.70'
DECODE_IP='61.47.19.71'
PREFILL_PORT=8810
DECODE_PORT=8811
BOOTSTRAP_PORT=8998
ROUTER_HOST="$PREFILL_IP"
ROUTER_PORT=8000

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
export no_proxy=127.0.0.1,localhost,${PREFILL_IP},${DECODE_IP},${no_proxy:-}

if [[ "${1:-server}" == "router" ]]; then
    exec sgl-router \
        --model-id "$MODEL_NAME" \
        --no-tokenizer \
        --worker-urls "http://${PREFILL_IP}:${PREFILL_PORT}" "http://${DECODE_IP}:${DECODE_PORT}" \
        --host "$ROUTER_HOST" --port "$ROUTER_PORT" \
        --policy round_robin \
        --request-timeout-secs 7200 \
        --stale-request-timeout-secs 7200 \
        --retry-max-attempts 1
elif [[ "${1:-server}" != "server" ]]; then
    echo "Usage: bash $0 [server|router]"
    exit 1
fi

# Detect local IP
LOCAL_HOST1=$(hostname -I | awk -F ' ' '{print $1}')
LOCAL_HOST2=$(hostname -I | awk -F ' ' '{print $2}')
echo "LOCAL_HOST1=${LOCAL_HOST1} LOCAL_HOST2=${LOCAL_HOST2}"

# Common environment variables

export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1
export SGLANG_OPT_USE_TILELANG_MHC_PRE=False
export SGLANG_OPT_USE_TILELANG_MHC_POST=False


export HCCL_SOCKET_IFNAME=enp196s0f0
export GLOO_SOCKET_IFNAME=enp196s0f0

# PD transfer
# export ASCEND_MF_LOG_LEVEL=2
export SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=1200
export SGLANG_DISAGGREGATION_WAITING_TIMEOUT=1200
MOONCAKE_PACKAGE_DIR="$(python3 -c 'import pathlib,mooncake; print(pathlib.Path(mooncake.__file__).parent)' | tail -1)"
MEMFABRIC_PACKAGE_DIR="$(python3 -c 'import pathlib,memfabric_hybrid; print(pathlib.Path(memfabric_hybrid.__file__).parent)' | tail -1)"
export LD_LIBRARY_PATH="$MEMFABRIC_PACKAGE_DIR/lib:$MOONCAKE_PACKAGE_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MC_USE_TENT=1
export MC_TENT_CONF="/home/c00931237/memfabric_tent.json"
export MF_PROTOCOL=device_sdma
export MF_TRANSFER_TIMEOUT=10000
export ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE=true
unset MC_FORCE_TCP MF_DATA_OP_TYPE SGLANG_MF_SPLIT_PROTOCOLS

export TORCH_TRANSFER_TO_NPU=1
export TORCHINDUCTOR_NPU_BACKEND=ascendc

unset ASCEND_LAUNCH_BLOCKING

# Arguments shared by prefill and decode launch commands
COMMON_ARGS=(
    --model-path $MODEL_PATH
    --speculative-draft-model-path $MODEL_PATH
    --speculative-algorithm NEXTN
    --speculative-num-steps 5
    --speculative-eagle-topk 1
    --speculative-num-draft-tokens 6
    --quantization modelslim
    --kv-cache-dtype int8
    --indexer-kv-cache-dtype int8
    --device npu
    --disaggregation-transfer-backend mooncake
    --disaggregation-bootstrap-port ${BOOTSTRAP_PORT}
    --attention-backend ascend
    --trust-remote-code
    --disable-multimodal
    --served-model-name "$MODEL_NAME"
    --nnodes 1
    --moe-a2a-backend deepep
    --load-balance-method round_robin
    --page-size 128
    --watchdog-timeout 9000
    --mamba-track-interval 512
)

# Launch on matched node
if [[ "$LOCAL_HOST1" == "$PREFILL_IP" || "$LOCAL_HOST2" == "$PREFILL_IP" ]]; then
    echo "Starting PREFILL node on ${PREFILL_IP}"

    # Prefill specific environment
    export HCCL_BUFFSIZE=1200
    export DEEPEP_HCCL_BUFFSIZE=1200
    export DEEPEP_NORMAL_LONG_SEQ_ROUND=128
    export DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=1024
    export DEEP_NORMAL_MODE_USE_INT8_QUANT=1
    export HCCL_IF_BASE_PORT=61000

    # export ENABLE_PROFILING=1

    python3 -m sglang.launch_server \
        "${COMMON_ARGS[@]}" \
        --disaggregation-mode prefill \
        --dist-init-addr ${PREFILL_IP}:5000 \
        --tp-size 4 \
        --pp-size 4 \
        --attn-dp-size 2 \
        --enable-dp-lm-head \
        --deepep-mode normal \
        --mem-fraction-static 0.78 \
        --max-running-requests 32 \
        --chunked-prefill-size 16384 \
        --max-prefill-tokens 16384 \
        --enable-hierarchical-cache \
        --hicache-io-backend kernel_ascend \
        --hicache-mem-layout page_first \
        --hicache-write-policy write_through \
        --hicache-ratio 1.5 \
        --host ${PREFILL_IP} --port ${PREFILL_PORT}
        # --enable-prefill-cp \
        # --cp-strategy interleave \
        # --attn-cp-size 4 \
        # --moe-dense-tp 1 \

elif [[ "$LOCAL_HOST1" == "$DECODE_IP" || "$LOCAL_HOST2" == "$DECODE_IP" ]]; then
    echo "Starting DECODE node on ${DECODE_IP}"

    export HCCL_BUFFSIZE=512
    export DEEPEP_HCCL_BUFFSIZE=512
    export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=32 # 保证高于 NEXTN * BS
    export SGLANG_ENABLE_SPEC_V2=1
    export SGLANG_SPEC_ENABLE_OVERLAP_REFLOW=1
    export SGLANG_NPU_USE_MULTI_STREAM=1
    export TASK_QUEUE_ENABLE=0
    export HCCL_IF_BASE_PORT=61010

    # export ENABLE_PROFILING=1

    python3 -m sglang.launch_server \
        "${COMMON_ARGS[@]}" \
        --disaggregation-mode decode \
        --disaggregation-decode-enable-radix-cache \
        --dist-init-addr ${DECODE_IP}:5000 \
        --tp-size 16 \
        --pp-size 1 \
        --attn-dp-size 16 \
        --deepep-mode low_latency \
        --mem-fraction-static 0.85 \
        --max-running-requests 64 \
        --cuda-graph-max-bs-decode 16 \
        --host ${DECODE_IP} --port ${DECODE_PORT}
        # --ep-size 16 \
        # --disable-shared-experts-fusion \

else
    echo "ERROR: Local IP (${LOCAL_HOST1}/${LOCAL_HOST2}) does not match prefill (${PREFILL_IP}) or decode (${DECODE_IP})"
    exit 1
fi

```