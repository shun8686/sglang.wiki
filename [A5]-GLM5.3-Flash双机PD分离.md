# 不开hicache
```shell

#!/usr/bin/env bash
set -eo pipefail

# =========================
# Basic Configuration
# =========================
MODEL_PATH=/mnt/weight/GLM-5.3-Flash-w8a8-mxfp8

PREFILL_IP=141.61.45.105
DECODE_IP=141.61.45.113

PREFILL_PORT=18815
DECODE_PORT=18816

# =========================
# Network Environment
# =========================
cd "$WORK"

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY

export no_proxy="127.0.0.1,localhost,$PREFILL_IP,$DECODE_IP,${no_proxy:-}"
export NO_PROXY="$no_proxy"

# =========================
# Router
# =========================
if [[ "${1:-}" == "router" ]]; then
    shift
    exec /usr/local/bin/sgl-router \
        --model-id GLM-5.3-Flash \
        --no-tokenizer \
        --worker-urls "http://$PREFILL_IP:$PREFILL_PORT" "http://$DECODE_IP:$DECODE_PORT" \
        --host "$PREFILL_IP" \
        --port 8001 \
        --policy round_robin \
        --request-timeout-secs 600 "$@"
fi

# =========================
# Ascend Environment
# =========================
source /usr/local/Ascend/ascend-toolkit/set_env.sh

source "$ASCEND_OPP_PATH/vendors/customize/bin/set_env.bash"
source "$ASCEND_OPP_PATH/vendors/custom_transformer/bin/set_env.bash"

unset ASCEND_LAUNCH_BLOCKING

# =========================
# Mooncake / MemFabric
# =========================
export SGLANG_MOONCAKE_TRANSFER_ENGINE=tent
export MF_PROTOCOL=device_urma

export SGLANG_TENT_CONFIG_OVERRIDE='{"log_level":"info","metrics":{"enabled":false},"transports":{"rdma":{"enable":false},"tcp":{"enable":false},"nvlink":{"enable":false},"ascend_direct":{"enable":false},"memfabric":{"enable":true}}}'

MF_LIB_DIR=$(python3 -c 'from importlib.metadata import distribution; print(distribution("memfabric_hybrid").locate_file("memfabric_hybrid/lib"))')
export LD_LIBRARY_PATH="$MF_LIB_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# =========================
# SGLang Environment
# =========================
export SGLANG_NPU_PROFILING=0
export SGLANG_OPT_FUSE_MHC_POST_PRE=0

export SGLANG_ENABLE_JIT_DEEPGEMM=False
export SGLANG_OPT_DEEPGEMM_HC_PRENORM=False

export SGLANG_OPT_USE_TILELANG_MHC_PRE=False
export SGLANG_OPT_USE_TILELANG_MHC_POST=False

export HCCL_BUFFSIZE=1024
export DEEPEP_HCCL_BUFFSIZE=1024

export TORCHDYNAMO_DISABLE=1
export TASK_QUEUE_ENABLE=0
export PYTHONUNBUFFERED=1

# =========================
# Prefill
# =========================
if [[ "${1:-}" == "prefill" ]]; then
    shift
    export SGLANG_HOST_IP="$PREFILL_IP"

    exec python3 -m sglang.launch_server \
        --model-path "$MODEL_PATH" \
        --served-model-name GLM-5.3-Flash \
        --quantization modelslim \
        --load-format auto \
        --trust-remote-code \
        --device npu \
        --attention-backend ascend \
        --tp-size 8 \
        --pp-size 1 \
        --attn-dp-size 1 \
        --ep-size 1 \
        --nnodes 1 \
        --disaggregation-mode prefill \
        --disaggregation-bootstrap-port 19001 \
        --disaggregation-transfer-backend mooncake \
        --context-length 133120 \
        --chunked-prefill-size 40960 \
        --max-prefill-tokens 40960 \
        --mem-fraction-static 0.86 \
        --page-size 64 \
        --max-running-requests 32 \
        --kv-cache-dtype fp8_e4m3 \
        --speculative-draft-model-path "$MODEL_PATH" \
        --speculative-draft-kv-cache-dtype bf16 \
        --speculative-algorithm NEXTN \
        --speculative-num-steps 4 \
        --speculative-eagle-topk 1 \
        --speculative-num-draft-tokens 5 \
        --watchdog-timeout 1200 \
        --cuda-graph-bs-decode 1 4 8 12 16 24 32 \
        --enable-metrics \
        --enable-cache-report \
        --enable-prefill-cp \
        --attn-cp-size 8 \
        --cp-strategy interleave \
        --mamba-track-interval 512 \
        --host "$PREFILL_IP" \
        --port "$PREFILL_PORT" "$@"
fi

# =========================
# Decode
# =========================
if [[ "${1:-}" == "decode" ]]; then
    shift
    export SGLANG_HOST_IP="$DECODE_IP"
    export SGLANG_DECODE_STATE_FREE_RADIX=1

    exec python3 -m sglang.launch_server \
        --model-path "$MODEL_PATH" \
        --served-model-name GLM-5.3-Flash \
        --quantization modelslim \
        --load-format auto \
        --trust-remote-code \
        --device npu \
        --attention-backend ascend \
        --tp-size 8 \
        --pp-size 1 \
        --attn-dp-size 1 \
        --ep-size 1 \
        --nnodes 1 \
        --disaggregation-mode decode \
        --disaggregation-bootstrap-port 19001 \
        --disaggregation-transfer-backend mooncake \
        --context-length 133120 \
        --mem-fraction-static 0.86 \
        --page-size 64 \
        --max-running-requests 48 \
        --kv-cache-dtype fp8_e4m3 \
        --speculative-draft-model-path "$MODEL_PATH" \
        --speculative-draft-kv-cache-dtype bf16 \
        --speculative-algorithm NEXTN \
        --speculative-num-steps 4 \
        --speculative-eagle-topk 1 \
        --speculative-num-draft-tokens 5 \
        --watchdog-timeout 1200 \
        --cuda-graph-bs-decode 1 4 8 12 16 24 32 40 48 \
        --enable-metrics \
        --enable-cache-report \
        --disaggregation-decode-enable-radix-cache \
        --host "$DECODE_IP" \
        --port "$DECODE_PORT" "$@"
fi

echo "Usage: bash $0 {prefill|decode|router} [extra arguments]" >&2
exit 2

```

# 开hicache
```shell

#!/usr/bin/env bash
set -eo pipefail

# =========================
# Basic Configuration
# =========================
MODEL_PATH=/mnt/weight/GLM-5.3-Flash-w8a8-mxfp8

PREFILL_IP=141.61.45.105
DECODE_IP=141.61.45.113

PREFILL_PORT=18815
DECODE_PORT=18816

# =========================
# Network Environment
# =========================
cd "$WORK"

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY

export no_proxy="127.0.0.1,localhost,$PREFILL_IP,$DECODE_IP,${no_proxy:-}"
export NO_PROXY="$no_proxy"

# =========================
# Router
# =========================
if [[ "${1:-}" == "router" ]]; then
    shift
    exec /usr/local/bin/sgl-router \
        --model-id GLM-5.3-Flash \
        --no-tokenizer \
        --worker-urls "http://$PREFILL_IP:$PREFILL_PORT" "http://$DECODE_IP:$DECODE_PORT" \
        --host "$PREFILL_IP" \
        --port 8001 \
        --policy round_robin \
        --request-timeout-secs 7200 "$@"
fi

# =========================
# Ascend Environment
# =========================
source /usr/local/Ascend/ascend-toolkit/set_env.sh

source "$ASCEND_OPP_PATH/vendors/customize/bin/set_env.bash"
source "$ASCEND_OPP_PATH/vendors/custom_transformer/bin/set_env.bash"

unset ASCEND_LAUNCH_BLOCKING

# =========================
# Mooncake / MemFabric
# =========================
export SGLANG_MOONCAKE_TRANSFER_ENGINE=tent
export MF_PROTOCOL=device_urma

export SGLANG_TENT_CONFIG_OVERRIDE='{"log_level":"info","metrics":{"enabled":false},"transports":{"rdma":{"enable":false},"tcp":{"enable":false},"nvlink":{"enable":false},"ascend_direct":{"enable":false},"memfabric":{"enable":true}}}'

MF_LIB_DIR=$(python3 -c 'from importlib.metadata import distribution; print(distribution("memfabric_hybrid").locate_file("memfabric_hybrid/lib"))')
export LD_LIBRARY_PATH="$MF_LIB_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# =========================
# SGLang Environment
# =========================
export SGLANG_NPU_PROFILING=0
export SGLANG_OPT_FUSE_MHC_POST_PRE=0

export SGLANG_ENABLE_JIT_DEEPGEMM=False
export SGLANG_OPT_DEEPGEMM_HC_PRENORM=False

export SGLANG_OPT_USE_TILELANG_MHC_PRE=False
export SGLANG_OPT_USE_TILELANG_MHC_POST=False

export HCCL_BUFFSIZE=1024
export DEEPEP_HCCL_BUFFSIZE=1024

export TORCHDYNAMO_DISABLE=1
export TASK_QUEUE_ENABLE=0
export PYTHONUNBUFFERED=1

export HCCL_CONNECT_TIMEOUT=1800
export HCCL_EXEC_TIMEOUT=1800

# =========================
# Prefill
# =========================
if [[ "${1:-}" == "prefill" ]]; then
    shift
    export SGLANG_HOST_IP="$PREFILL_IP"

    export MC_USE_TENT=1
    export MF_PROTOCOL=device_sdma
    export MF_STORE_PROTOCOL=device_sdma
    export MF_TRANSFER_TIMEOUT=10000
    export MC_TENT_CONF=/tmp/memfabric_tent.json
    export SGLANG_HICACHE_MOONCAKE_REUSE_TE=0

    exec python3 -m sglang.launch_server \
        --model-path "$MODEL_PATH" \
        --served-model-name GLM-5.3-Flash \
        --quantization modelslim \
        --load-format auto \
        --trust-remote-code \
        --device npu \
        --attention-backend ascend \
        --tp-size 8 \
        --pp-size 1 \
        --attn-dp-size 1 \
        --ep-size 1 \
        --nnodes 1 \
        --disaggregation-mode prefill \
        --disaggregation-bootstrap-port 19001 \
        --disaggregation-transfer-backend mooncake \
        --context-length 133120 \
        --chunked-prefill-size 40960 \
        --max-prefill-tokens 40960 \
        --mem-fraction-static 0.86 \
        --page-size 64 \
        --max-running-requests 32 \
        --kv-cache-dtype fp8_e4m3 \
        --speculative-draft-model-path "$MODEL_PATH" \
        --speculative-draft-kv-cache-dtype bf16 \
        --speculative-algorithm NEXTN \
        --speculative-num-steps 4 \
        --speculative-eagle-topk 1 \
        --speculative-num-draft-tokens 5 \
        --watchdog-timeout 9000 \
        --cuda-graph-bs-decode 1 4 8 12 16 24 32 \
        --enable-metrics \
        --enable-cache-report \
        --enable-hierarchical-cache \
        --hicache-size 1.2 \
        --hicache-io-backend kernel_ascend \
        --hicache-mem-layout page_first \
        --hicache-write-policy write_through \
        --hicache-storage-prefetch-policy wait_complete \
        --hicache-storage-backend mooncake \
        --hicache-storage-backend-extra-config '{"master_server_address":"$PREFILL_IP:50051","master_metrics_port":9003,"metadata_server": "P2PHANDSHAKE", "protocol": "ascend","global_segment_size": "16gb", "local_hostname": "$PREFILL_IP","extra_backend_tag": "pd-1p1d-glm53-flash"}' \
        --enable-prefill-cp \
        --attn-cp-size 8 \
        --cp-strategy interleave \
        --mamba-track-interval 512 \
        --host "$PREFILL_IP" \
        --port "$PREFILL_PORT" "$@"
fi

# =========================
# Decode
# =========================
if [[ "${1:-}" == "decode" ]]; then
    shift
    export SGLANG_HOST_IP="$DECODE_IP"
    export SGLANG_DECODE_STATE_FREE_RADIX=1

    exec python3 -m sglang.launch_server \
        --model-path "$MODEL_PATH" \
        --served-model-name GLM-5.3-Flash \
        --quantization modelslim \
        --load-format auto \
        --trust-remote-code \
        --device npu \
        --attention-backend ascend \
        --tp-size 8 \
        --pp-size 1 \
        --attn-dp-size 1 \
        --ep-size 1 \
        --nnodes 1 \
        --disaggregation-mode decode \
        --disaggregation-bootstrap-port 19001 \
        --disaggregation-transfer-backend mooncake \
        --context-length 133120 \
        --mem-fraction-static 0.86 \
        --page-size 64 \
        --max-running-requests 48 \
        --kv-cache-dtype fp8_e4m3 \
        --speculative-draft-model-path "$MODEL_PATH" \
        --speculative-draft-kv-cache-dtype bf16 \
        --speculative-algorithm NEXTN \
        --speculative-num-steps 4 \
        --speculative-eagle-topk 1 \
        --speculative-num-draft-tokens 5 \
        --watchdog-timeout 9000 \
        --cuda-graph-bs-decode 1 4 8 12 16 24 32 40 48 \
        --enable-metrics \
        --enable-cache-report \
        --disaggregation-decode-enable-radix-cache \
        --host "$DECODE_IP" \
        --port "$DECODE_PORT" "$@"
fi

echo "Usage: bash $0 {prefill|decode|router} [extra arguments]" >&2
exit 2

```
/tmp/memfabric_tent.json
```json
{
    "metadata_type": "p2p",
    "rpc_server_hostname": "127.0.0.1",
    "rpc_server_port": 0,
    "log_level": "info",
    "transports": {
        "memfabric": {"enable": True},
        "ascend_direct": {"enable": False},
        "rdma": {"enable": False},
        "tcp": {"enable": False},
        "shm": {"enable": False},
        "gds": {"enable": False},
        "hp_tcp": {"enable": False},
        "fabric": {"enable": False},
        "mnnvl": {"enable": False},
        "nvlink": {"enable": False},
    },
    "policy": [
        {
            "name": "default_memory",
            "segment_type": "memory",
            "transports": ["memfabric"],
        }
    ],
}
```

